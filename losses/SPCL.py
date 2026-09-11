import torch
import torch.nn as nn
import torch.nn.functional as F
 
class SupervisedContrastiveEmbeddingLoss(nn.Module):
    def __init__(self, temperature: float = 1.0, max_samples: int = 512):
        super().__init__()
        self.tau = temperature
        self.max_samples = max_samples
 
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if embeddings.shape[0] > self.max_samples:
            idx = torch.randperm(embeddings.shape[0], device=embeddings.device)[:self.max_samples]
            embeddings = embeddings[idx]
            labels = labels[idx]
 
        embeddings = F.normalize(embeddings, dim=1)           
        N = embeddings.shape[0]
  
        sim_matrix = torch.matmul(embeddings, embeddings.T) / self.tau
  
        labels_col = labels.unsqueeze(1)                      
        labels_row = labels.unsqueeze(0)                     
        positive_mask = (labels_col == labels_row).float()   
        self_mask     = torch.eye(N, device=embeddings.device)
        positive_mask = positive_mask * (1 - self_mask)      
  
        exp_sim = torch.exp(sim_matrix) * (1 - self_mask)     
        log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)   
  
        log_prob = sim_matrix - log_denom                     
 
        n_positives = positive_mask.sum(dim=1).clamp(min=1)
        loss = -(positive_mask * log_prob).sum(dim=1) / n_positives
 
        return loss.mean()

 
class PrototypicalContrastiveLoss(nn.Module):
    def __init__(
        self,
        n_prototypes: int   = 2,
        margin:       float = 1.0,
        w1:           float = 1.0,
        w0:           float = 1.0,
        max_samples:  int   = 512,
    ):
        super().__init__()
        self.n_p = n_prototypes
        self.m   = margin
        self.w1  = w1
        self.w0  = w0
        self.max_samples = max_samples
 
    def _compute_prototypes(
        self,
        embeddings: torch.Tensor,  
        labels:     torch.Tensor,   
    ) -> torch.Tensor:               
        fg_emb = embeddings[labels == 1]                   
        if fg_emb.shape[0] == 0:
            return torch.zeros(self.n_p, embeddings.shape[1], device=embeddings.device)
 
        if self.n_p == 1 or fg_emb.shape[0] < self.n_p:
            mean = fg_emb.mean(dim=0, keepdim=True)            
            return mean.expand(self.n_p, -1)
  
        step = max(1, fg_emb.shape[0] // self.n_p)
        prototypes = fg_emb[::step][:self.n_p].clone()       
  
        for _ in range(2):
            dists = 1 - torch.matmul(F.normalize(fg_emb, dim=1),
                                     F.normalize(prototypes, dim=1).T)
            assign = dists.argmin(dim=1)                    
            for k in range(self.n_p):
                mask = assign == k
                if mask.any():
                    prototypes[k] = fg_emb[mask].mean(dim=0)
 
        return F.normalize(prototypes, dim=1)                  
 
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if embeddings.shape[0] > self.max_samples:
            idx = torch.randperm(embeddings.shape[0], device=embeddings.device)[:self.max_samples]
            embeddings = embeddings[idx]
            labels = labels[idx]
 
        embeddings = F.normalize(embeddings, dim=1)
        prototypes = self._compute_prototypes(embeddings, labels) 
        prototypes = prototypes.detach()  
 
        total = torch.tensor(0.0, device=embeddings.device)
        N = embeddings.shape[0]
 
        for k in range(self.n_p):
            p_k = prototypes[k]                                   
            cos_sim = (embeddings * p_k.unsqueeze(0)).sum(dim=1)   
            dist    = 1.0 - cos_sim                                 
  
            fg_term = self.w1 * labels.float() * dist.pow(2)
  
            bg_term = self.w0 * (1 - labels.float()) * \
                      F.relu(self.m - dist).pow(2)
 
            total = total + (fg_term + bg_term).mean()
 
        return total / self.n_p
 
  
class SPCL(nn.Module):
    def __init__(
        self,
        temperature:  float = 1.0,
        n_prototypes: int   = 2,
        margin:       float = 1.0,
        w1:           float = 1.0,
        w0:           float = 1.0,
        max_samples:  int   = 512,
        sce_weight:   float = 1.0,
        pcl_weight:   float = 1.0,
    ):
        super().__init__()
        self.sce = SupervisedContrastiveEmbeddingLoss(temperature, max_samples)
        self.pcl = PrototypicalContrastiveLoss(n_prototypes, margin, w1, w0, max_samples)
        self.sce_w = sce_weight
        self.pcl_w = pcl_weight
 
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.sce_w * self.sce(embeddings, labels) + \
               self.pcl_w * self.pcl(embeddings, labels)
