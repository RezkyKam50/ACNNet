import torch.nn.functional as F
import torch
import torch.nn as nn
from escnn import gspaces, nn as enn
from models.ec_conv import CEConv2d
from timm.layers import DropPath
import numpy as np
import math
from models.d3 import D3

from torch.nn.utils import spectral_norm

class GhostModule(nn.Module):
    def __init__(self, inp, oup, kernel_size=3, ratio=2, dw_size=3, stride=1):
        super(GhostModule, self).__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels*(ratio-1)
        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size//2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.PReLU(init_channels)
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size//2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.PReLU(new_channels)
        )
        nn.init.kaiming_normal_(self.primary_conv[0].weight, a=0.01, mode='fan_in', nonlinearity="leaky_relu")
        nn.init.kaiming_normal_(self.cheap_operation[0].weight, a=0.01, mode='fan_in', nonlinearity="leaky_relu")
        nn.init.constant_(self.cheap_operation[1].weight, 0)
        nn.init.constant_(self.cheap_operation[1].bias, 0)

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1,x2], dim=1)
        return out[:,:self.oup,:,:]

class BlurPoolV2(nn.Module):
    def __init__(self, channels, pad_type='reflect', filt_size=4, stride=2, pad_off=0):
        super(BlurPoolV2, self).__init__()
        "https://arxiv.org/abs/1904.11486"
        self.filt_size = filt_size
        self.pad_off = pad_off
        self.pad_sizes = [int(1.*(filt_size-1)/2), int(np.ceil(1.*(filt_size-1)/2)), int(1.*(filt_size-1)/2), int(np.ceil(1.*(filt_size-1)/2))]
        self.pad_sizes = [pad_size+pad_off for pad_size in self.pad_sizes]
        self.stride = stride
        self.off = int((self.stride-1)/2.)
        self.channels = channels
        if(self.filt_size==1):
            a = np.array([1.,])
        elif(self.filt_size==2):
            a = np.array([1., 1.])
        elif(self.filt_size==3):
            a = np.array([1., 2., 1.])
        elif(self.filt_size==4):    
            a = np.array([1., 3., 3., 1.])
        elif(self.filt_size==5):    
            a = np.array([1., 4., 6., 4., 1.])
        elif(self.filt_size==6):    
            a = np.array([1., 5., 10., 10., 5., 1.])
        elif(self.filt_size==7):    
            a = np.array([1., 6., 15., 20., 15., 6., 1.])
        filt = torch.Tensor(a[:,None]*a[None,:])
        filt = filt/torch.sum(filt)
        self.register_buffer('filt', filt[None,None,:,:].repeat((self.channels,1,1,1)))
        self.pad = self.get_pad_layer(pad_type)(self.pad_sizes)

    def get_pad_layer(self, pad_type):
        if(pad_type in ['refl','reflect']):
            PadLayer = nn.ReflectionPad2d
        elif(pad_type in ['repl','replicate']):
            PadLayer = nn.ReplicationPad2d
        elif(pad_type=='zero'):
            PadLayer = nn.ZeroPad2d
        else:
            print('Pad type [%s] not recognized'%pad_type)
        return PadLayer

    def forward(self, inp):
        if(self.filt_size==1):
            if(self.pad_off==0):
                return inp[:,:,::self.stride,::self.stride]    
            else:
                return self.pad(inp)[:,:,::self.stride,::self.stride]
        else:
            return F.conv2d(self.pad(inp), self.filt, stride=self.stride, groups=inp.shape[1])

class Downsample(nn.Module):
    def __init__(self, channels, kernel, stride, method="d3"):
        super().__init__()
        if method == "d3":
            self.pool = D3(
                in_chans=channels,
                kernel_size=kernel,
                stride=stride,
                gate_mode='sigmoid',
                hidden_factor=16,
                weight_k_size=3,
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type='GELU'),
                aggregate_mode='learned',
                split_ratio=0.3,
            )
        elif method == "blurpool":
            self.pool = BlurPoolV2(channels, "reflect", filt_size=3, stride=stride)
        elif method == "maxpool":
            self.pool = nn.MaxPool2d(stride, stride)

    def forward(self, x):
        return self.pool(x)

class EquivEncoderBlock(nn.Module):
    def __init__(self, in_type: enn.FieldType, out_c, kernel ,N=8):
        super().__init__()
        gspace = in_type.gspace  # reuse the incoming gspace, don't create a new one
        self.in_type  = in_type
        self.mid_type = enn.FieldType(gspace, (out_c//N) * [gspace.regular_repr])
        self.out_type = enn.FieldType(gspace, (out_c//N) * [gspace.regular_repr])

        self.conv = enn.SequentialModule(
            enn.R2Conv(self.in_type, self.mid_type, kernel, padding=1 if kernel == 3 else 0, bias=False),
            enn.InnerBatchNorm(self.mid_type),
            enn.LeakyReLU(self.mid_type, inplace=True),
            enn.R2Conv(self.mid_type, self.out_type, kernel, padding=1 if kernel == 3 else 0, bias=False),
            enn.InnerBatchNorm(self.out_type),
            enn.LeakyReLU(self.out_type, inplace=True),
        )

        self.pool = enn.PointwiseAvgPoolAntialiased(self.out_type, sigma=0.66, stride=2)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d,)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: enn.GeometricTensor):
        out = self.conv(x)
        return out, self.pool(out)
    
class EquivBottleneck(nn.Module):
    def __init__(self, in_type: enn.FieldType, out_c: int, kernel ,N: int = 4):
        super().__init__()
        gspace = in_type.gspace
        self.in_type = in_type
        mid_c = out_c // 2  
        self.mid_type = enn.FieldType(gspace, (mid_c // N) * [gspace.regular_repr])
        self.out_type = enn.FieldType(gspace, (out_c // N) * [gspace.regular_repr])
        self.bottleneck = enn.SequentialModule(
            enn.R2Conv(self.in_type, self.mid_type, kernel, padding=1 if kernel == 3 else 0, bias=False),
            enn.InnerBatchNorm(self.mid_type),
            enn.LeakyReLU(self.mid_type, inplace=True),
            enn.R2Conv(self.mid_type, self.out_type, kernel, padding=1 if kernel == 3 else 0, bias=False),
            enn.InnerBatchNorm(self.out_type),
            enn.LeakyReLU(self.out_type, inplace=True)
        )
    def forward(self, x: enn.GeometricTensor) -> enn.GeometricTensor:
        return self.bottleneck(x)
    
class EquivDecoderBlock(nn.Module):
    def __init__(self, in_type: enn.FieldType, out_c, N=8):
        super().__init__()
        gspace = in_type.gspace
        mid_c = out_c // N
        self.out_type = enn.FieldType(gspace, mid_c * [gspace.regular_repr])

        self.conv3 = enn.R2Conv(in_type, self.out_type, 3, padding=1, bias=False)
        self.conv5 = enn.R2Conv(in_type, self.out_type, 5, padding=2, bias=False)
        self.conv7 = enn.R2Conv(in_type, self.out_type, 7, padding=3, bias=False)
        self.cat_type = enn.FieldType(gspace, (3 * mid_c) * [gspace.regular_repr])
        self.fuse = enn.R2Conv(self.cat_type, self.out_type, 1, bias=False)
        self.bn   = enn.InnerBatchNorm(self.out_type)
        self.act  = enn.LeakyReLU(self.out_type, inplace=True)
        self.residual = enn.R2Conv(in_type, self.out_type, 1, bias=False)
        self.bn_res   = enn.InnerBatchNorm(self.out_type)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d,)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', a=0.01, nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out3 = self.conv3(x)
        out5 = self.conv5(x)
        out7 = self.conv7(x)
        combined = enn.GeometricTensor(
            torch.cat([out3.tensor, out5.tensor, out7.tensor], dim=1),
            self.cat_type
        )
        main = self.act(self.bn(self.fuse(combined)))
        res  = self.bn_res(self.residual(x))

        return enn.GeometricTensor(main.tensor + res.tensor, self.out_type)

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            GhostModule(in_c, out_c, 3, 2, 3, 1),
            nn.BatchNorm2d(out_c)
        )
        nn.init.constant_(self.conv[1].weight, 0)
    def forward(self, x):
        return self.conv(x)
    
class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBlock(in_c, out_c),
        )
    def forward(self, x):
        return self.conv(x)
    

class PAGeN(nn.Module):
    def __init__(self,
                 n_channels=3,
                 n_classes=2,
                 topology       =   [32, 64, 128, 256, 512],
                 N_Rot          =   2,
                 upsample      =   "maxpool",
                 return_prototype=True,
                 ):
        super().__init__()
        "Prithvi AutoGeometric Convolutional Networks"
        self.return_prototype   = return_prototype

        f1, f2, f3, f4, f5 = topology
        rc = f1  # reduction_channels

        N = N_Rot
        gspace   = gspaces.rot2dOnR2(N=N)
        in_type1 = enn.FieldType(gspace, n_channels * [gspace.trivial_repr])

        self.e1 = EquivEncoderBlock(in_type1,         f1, kernel=3, N=N)
        self.e2 = EquivEncoderBlock(self.e1.out_type, f2, kernel=3, N=N)
        self.e3 = EquivEncoderBlock(self.e2.out_type, f3, kernel=3, N=N)
        self.e4 = EquivEncoderBlock(self.e3.out_type, f4, kernel=3, N=N)
        self.e5 = EquivBottleneck(self.e4.out_type  , f5, kernel=3, N=N)

        self.e1_d4 = nn.Conv2d(f1, rc, kernel_size=1);  self.e2_d4 = nn.Conv2d(f2, rc, kernel_size=1)
        self.e3_d4 = nn.Conv2d(f3, rc, kernel_size=1);  self.e4_d4 = nn.Conv2d(f4, rc, kernel_size=1)
        self.e5_d4 = nn.Conv2d(f5, rc, kernel_size=1)  
        self.d4    = DecoderBlock(rc * 6, rc)  

        self.e1_d3 = nn.Conv2d(f1, rc, kernel_size=1);  self.e2_d3 = nn.Conv2d(f2, rc, kernel_size=1)
        self.e3_d3 = nn.Conv2d(f3, rc, kernel_size=1);  self.e4_d3 = nn.Conv2d(rc, rc, kernel_size=1)
        self.e5_d3 = nn.Conv2d(f5, rc, kernel_size=1)  
        self.d3    = DecoderBlock(rc * 6, rc) 

        self.e1_d2 = nn.Conv2d(f1, rc, kernel_size=1);  self.e2_d2 = nn.Conv2d(f2, rc, kernel_size=1)
        self.e3_d2 = nn.Conv2d(rc, rc, kernel_size=1);  self.e4_d2 = nn.Conv2d(rc, rc, kernel_size=1)
        self.e5_d2 = nn.Conv2d(f5, rc, kernel_size=1)  
        self.d2    = DecoderBlock(rc * 6, rc)  

        self.e1_d1 = nn.Conv2d(f1, rc, kernel_size=1);  self.e2_d1 = nn.Conv2d(rc, rc, kernel_size=1)
        self.e3_d1 = nn.Conv2d(rc, rc, kernel_size=1);  self.e4_d1 = nn.Conv2d(rc, rc, kernel_size=1)
        self.e5_d1 = nn.Conv2d(f5, rc, kernel_size=1)  
        self.d1    = DecoderBlock(rc * 6, rc)  

        self.d4_eq = EquivDecoderBlock(self.e4.out_type, f4, N=N)  # takes e4_g
        self.d3_eq = EquivDecoderBlock(self.e3.out_type, f3, N=N)  # takes e3_g
        self.d2_eq = EquivDecoderBlock(self.e2.out_type, f2, N=N)  # takes e2_g
        self.d1_eq = EquivDecoderBlock(self.e1.out_type, f1, N=N)  # takes e1_g

        self.d4_eq_proj = nn.Conv2d(f4, rc, kernel_size=1)
        self.d3_eq_proj = nn.Conv2d(f3, rc, kernel_size=1)
        self.d2_eq_proj = nn.Conv2d(f2, rc, kernel_size=1)
        self.d1_eq_proj = nn.Conv2d(f1, rc, kernel_size=1)

        self.e1_d4_pool = \
            nn.Sequential(
                Downsample(f1, 8, 8, upsample)
            )
        self.e2_d4_pool = \
            nn.Sequential(
                Downsample(f2, 4, 4, upsample)
            )
        self.e3_d4_pool = \
            nn.Sequential(
                Downsample(f3, 2, 2, upsample)
            )
        self.e1_d3_pool = \
            nn.Sequential(
                Downsample(f1, 4, 4, upsample)
            )
        self.e2_d3_pool = \
            nn.Sequential(
                Downsample(f2, 2, 2, upsample)
            )
        self.e1_d2_pool = \
            nn.Sequential(
                Downsample(f1, 2, 2, upsample)
            )
        
        self.up2  = nn.Upsample(scale_factor=2,  mode="bilinear", align_corners=True)
        self.up4  = nn.Upsample(scale_factor=4,  mode="bilinear", align_corners=True)
        self.up8  = nn.Upsample(scale_factor=8,  mode="bilinear", align_corners=True)
        self.up16 = nn.Upsample(scale_factor=16, mode="bilinear", align_corners=True)
 

        self.y1 = nn.Conv2d(rc, n_classes, kernel_size=3, padding=1)
        if return_prototype:
            # rc = f1 (32)
            self.y2 = nn.Conv2d(rc, n_classes, kernel_size=3, padding=1)
            self.y3 = nn.Conv2d(rc, n_classes, kernel_size=3, padding=1)
            self.y4 = nn.Conv2d(rc, n_classes, kernel_size=3, padding=1)
            self.y5 = nn.Conv2d(f5, n_classes, kernel_size=3, padding=1)

    def encode(self, inputs):

        inputs = enn.GeometricTensor(inputs, self.e1.in_type)
        e1_g, p1g = self.e1(inputs) 
        e2_g, p2g = self.e2(p1g) 
        e3_g, p3g = self.e3(p2g)
        e4_g, p4g = self.e4(p3g) 
        e5_g = self.e5(p4g) 

        tensors = (
            e1_g.tensor ,
            e2_g.tensor ,
            e3_g.tensor ,
            e4_g.tensor ,
            e5_g.tensor
        )
        
        geometric_tensors = (
            e1_g, 
            e2_g, 
            e3_g, 
            e4_g
        )
        
        return tensors, geometric_tensors
    
    def decode(self, skips):
        (e1, e2, e3, e4, e5), \
        (g1, g2, g3, g4) = skips
 

        eq4 = self.d4_eq_proj(self.d4_eq(g4).tensor)
        eq3 = self.d3_eq_proj(self.d3_eq(g3).tensor)
        eq2 = self.d2_eq_proj(self.d2_eq(g2).tensor)
        eq1 = self.d1_eq_proj(self.d1_eq(g1).tensor)

        d4 = self.d4(torch.cat([
            self.e1_d4(self.e1_d4_pool(e1)),
            self.e2_d4(self.e2_d4_pool(e2)),
            self.e3_d4(self.e3_d4_pool(e3)),
            self.e4_d4(e4),
            self.e5_d4(self.up2(e5)),    
            eq4,
        ], dim=1))

        d3 = self.d3(torch.cat([
            self.e1_d3(self.e1_d3_pool(e1)),
            self.e2_d3(self.e2_d3_pool(e2)),
            self.e3_d3(e3),
            self.e4_d3(self.up2(d4)),   
            self.e5_d3(self.up4(e5)),   
            eq3,
        ], dim=1))

        d2 = self.d2(torch.cat([
            self.e1_d2(self.e1_d2_pool(e1)),
            self.e2_d2(e2),
            self.e3_d2(self.up2(d3)),   
            self.e4_d2(self.up4(d4)),   
            self.e5_d2(self.up8(e5)),  
            eq2,
        ], dim=1))

        d1 = self.d1(torch.cat([
            self.e1_d1(e1),
            self.e2_d1(self.up2(d2)),    
            self.e3_d1(self.up4(d3)),   
            self.e4_d1(self.up8(d4)),     
            self.e5_d1(self.up16(e5)),   
            eq1,
        ], dim=1))

        if self.return_prototype:
            return (
                self.y1(d1),
                self.up2(self.y2(d2)),    
                self.up4(self.y3(d3)),    
                self.up8(self.y4(d4)),    
                self.up16(self.y5(e5)),    
            )
        return self.y1(d1)

    def forward(self, x):
        skips = self.encode(x)
        out = self.decode(skips) 
        return out



'''

NCA Paper lists

https://share.google/aimode/u3imAldmUEB5s9eug

Shallow Water Eq.

Shallow Water Equations (SWE) come in several forms depending on dimensionality, wave approximations, and physical effects.⁠Wikipedia +1

Core Forms & Dimensionality

• 2D Depth-Averaged SWE: Integrates 3D incompressible Navier–Stokes equations over depth assuming hydrostatic pressure, tracking water depth/surface elevation and horizontal velocity components (u, v).⁠Hydrologic Engineering Center (.mil) +2
• 1D SWE (Saint-Venant Equations): Simplifies flow along a single direction for open channels, rivers, and surface runoff.⁠HAL.science +1
• Linearized SWE: Assumes small surface disturbances compared to resting depth (𝜂
≪𝐻
⁠), dropping nonlinear advection terms to study waves like tides, Rossby waves, and Kelvin waves—see the Cerebras Shallow-Water Equations project.⁠Cerebras +1

Simplified & Extended Variants

• Dynamic Wave: Retains full inertia, pressure gradient, gravity, and friction terms for fast-changing flows and steep waves.
• Diffusive Wave: Drops local and convective acceleration terms when friction dominates, balancing surface slope against bed friction.
• Kinematic Wave: Simplifies momentum further to a balance between gravity and friction, suited for steady or gradually varying overland flow.
• Reduced-Gravity & Layered SWE: Models vertically stratified or multi-layer fluids with density differences.
• Boussinesq-Type Extensions: Adds non-hydrostatic frequency dispersion to better capture shorter or steeper surface waves.
• Rotating / Geophysical SWE: Includes Coriolis terms (such as a β-plane approximation) plus wind stress and bottom friction for ocean and atmospheric dynamics.⁠YouTube·HEC RAS +3
For a compact fluid-simulation derivation, see the LIRIS Shallow Water Equations chapter.⁠Centre national de la recherche scientifique (CNRS)
If you share your application (such as river hydraulics, coastal/ocean modeling, flood inundation, or graphics/simulation) and preferred mathematical form (conservative vs. non-conservative, 1D vs. 2D), I can write out the exact equations and boundary conditions for your setup.

PINNs vs PINOs


Core Differences

• What they learn: PINNs approximate a single solution function for fixed parameters, boundary conditions, or geometries. PINOs learn a mapping between function spaces (like initial conditions, material fields, or boundary inputs to full solution fields).
• Generalization & speed: If parameters change in a PINN, you usually retrain from scratch. Once trained, a PINO handles new parameter instances or varying resolutions much faster per query, often with optional test-time fine-tuning.
• Physics enforcement: PINNs compute spatial/temporal derivatives directly with respect to input coordinates via automatic differentiation inside the loss function. PINOs combine neural operator architectures (such as Fourier Neural Operators) with PDE residual losses and data.

When to Use Which

• Choose PINNs when: You have a single PDE instance, irregular geometries or mesh-free setups, sparse noisy observations, or an inverse/parameter-identification problem where retraining for one setup is acceptable. Watch out for stiff optimization, sharp gradients, and spectral bias.
• Choose PINOs when: You need fast repeated evaluations across many initial conditions, coefficients, or geometries, or want resolution-invariant surrogates that still ground predictions in governing equations. They require higher upfront operator training costs and careful balancing of data and PDE loss terms.

'''