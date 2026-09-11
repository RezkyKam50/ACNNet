import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

# Reconstruct architecture

class CloudSegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        '''
        Code Class Description Priority
        0 Clear Pixels without cloud and cloud shadow contamination. They are primarily
        identified using bands B4- B3-B2, B1-B12-B13, and the cirrus band.
        
        1 Thick
        Cloud
        Opaque clouds that block all the reflected light from the Earth’s surface. We
        identify them by assuming clouds exhibit distinctive shapes and maintain
        higher reflectance values in bands B4-B3-B2, B1-B12-B13, and the cirrus band.
        
        2 Thin
        Cloud
        Semitransparent clouds that alter the surface spectral signal but still allow to
        recognize the background. This is the hardest class to identify. We utilize
        CloudApp [1] to better understand the background, both with and without
        cloud cover.
        
        3 Cloud
        Shadow
        Dark pixels where light is occluded by thick or thin clouds. Cloud shadows
        depend on clouds presence and, by considering the solar position, we can
        identify and map these shadows through a reasoned projection of the cloud
        shape.
        '''
        self.model = smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights=None,
            classes=4,
            in_channels=13
        )
        data = torch.load('pretrained/cloudsen12_models/UNetMobV2_V2.pt', map_location='cpu')
        self.model.load_state_dict(data)             

    def forward(self, x): # (1, 13, 512, 512)
        return self.model(x) # Output shape: torch.Size([1, 4, 512, 512])




 

