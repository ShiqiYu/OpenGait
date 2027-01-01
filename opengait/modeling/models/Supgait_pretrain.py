from functools import partial

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from ..base_model import BaseModel


class Supgait_pretrain(BaseModel):
    """Pretrain the silhouette and parsing branches on frozen DINOv2 features."""

    def build_network(self, model_cfg):
        """Build a separate pair of silhouette and parsing branches for each layer group."""
        self.pretrained_lvm = model_cfg["pretrained_lvm"]

        self.image_size = model_cfg["image_size"]
        self.sils_size = model_cfg["sils_size"]

        # Each group concatenates the channels of several transformer blocks.
        self.f4_dim = model_cfg['source_dim']
        self.total_layer_num = model_cfg["total_layer_num"]  
        self.group_layer_num = model_cfg["group_layer_num"]  
        assert self.total_layer_num % self.group_layer_num == 0
        self.num_FPN = self.total_layer_num // self.group_layer_num
        self.fc_dim = self.f4_dim * self.group_layer_num

        # The encoders produce latent features. The heads predict per-pixel classes.
        self.num_sils = model_cfg["num_sils"]
        self.num_parsing = model_cfg["num_parsing"]
        self.sils_dim = 2
        self.parsing_dim = 7

        self.Cross_Entropy = nn.NLLLoss()        
        self.Sils_Branch1_list = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.fc_dim, self.fc_dim // 2, kernel_size=1),
                nn.BatchNorm2d(self.fc_dim // 2),
                nn.GELU(),
                nn.Conv2d(self.fc_dim // 2, self.num_sils, kernel_size=1),
                nn.BatchNorm2d(self.num_sils),
                nn.GELU(),
            ) for _ in range(self.num_FPN)
        ])

        self.Sils_Branch2_list = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.num_sils, self.fc_dim // 2, kernel_size=1),
                nn.BatchNorm2d(self.fc_dim // 2),
                nn.GELU(),
                nn.Conv2d(self.fc_dim // 2, self.fc_dim, kernel_size=1),
            ) for _ in range(self.num_FPN)
        ])

        self.Sils_Head_list = nn.ModuleList([
            nn.Sequential(
                nn.Upsample(scale_factor=(self.sils_size // (self.image_size // 14)),
                            mode='bilinear', align_corners=False),
                nn.Conv2d(self.num_sils, self.sils_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.sils_dim),
                nn.Softmax(dim=1),
            ) for _ in range(self.num_FPN)
        ])

        self.Parsing_Branch1_list = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.fc_dim, self.fc_dim // 2, kernel_size=1),
                nn.BatchNorm2d(self.fc_dim // 2),
                nn.GELU(),
                nn.Conv2d(self.fc_dim // 2, self.num_parsing, kernel_size=1),
                nn.BatchNorm2d(self.num_parsing),
                nn.GELU(),
            ) for _ in range(self.num_FPN)
        ])

        self.Parsing_Branch2_list = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.num_parsing, self.fc_dim // 2, kernel_size=1),
                nn.BatchNorm2d(self.fc_dim // 2),
                nn.GELU(),
                nn.Conv2d(self.fc_dim // 2, self.fc_dim, kernel_size=1),
            ) for _ in range(self.num_FPN)
        ])

        self.Parsing_Head_list = nn.ModuleList([
            nn.Sequential(
                nn.Upsample(scale_factor=(self.sils_size // (self.image_size // 14)),
                            mode='bilinear', align_corners=False),
                nn.Conv2d(self.num_parsing, self.parsing_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(self.parsing_dim),
                nn.Softmax(dim=1),
            ) for _ in range(self.num_FPN)
        ])
        

    def init_DINOv2(self):
        from transformers import Dinov2Config, Dinov2Model
        config = Dinov2Config.from_pretrained(self.pretrained_lvm + "/config.json")
        self.Backbone = Dinov2Model.from_pretrained(
            self.pretrained_lvm, 
            config=config,
        )
        self.Backbone.cpu()
        self.msg_mgr.log_info(f'load model from: {self.pretrained_lvm}')

    def init_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight.data)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d, nn.BatchNorm1d)):
                if m.affine:
                    nn.init.normal_(m.weight.data, 1.0, 0.02)
                    nn.init.constant_(m.bias.data, 0.0)

        n_parameters = sum(p.numel() for p in self.parameters())
        self.msg_mgr.log_info('Expect Backbone Count: {:.5f}M'.format(n_parameters / 1e6))
        
        self.init_DINOv2()
        self.Backbone.eval()
        self.Backbone.requires_grad_(False)
        
        n_parameters = sum(p.numel() for p in self.parameters())
        self.msg_mgr.log_info('All Backbone Count: {:.5f}M'.format(n_parameters / 1e6))
        self.msg_mgr.log_info("=> init successfully")

    def preprocess(self, sils, image_size, mode='bilinear'):
        return F.interpolate(sils, (image_size*2, image_size), mode=mode, align_corners=False)

    def get_synced_weights(self):
        device = torch.device("cuda")
        if self.training:
            if torch.distributed.get_rank() == 0:
                idx = torch.multinomial(torch.tensor([0.5/3]*3 + [0.5/4]*4), 1).item()
                
                if idx < 3:  
                    weights = torch.eye(3, device=device)[idx]
                else:  
                    mix_size = 2 if idx <6 else 3
                    comb = [(0,1), (0,2), (1,2)][idx-3] if mix_size==2 else (0,1,2)
                    dirichlet = torch.distributions.Dirichlet(torch.ones(mix_size, device=device))
                    weights = torch.zeros(3, device=device)
                    weights[list(comb)] = dirichlet.sample()
            else:
                weights = torch.zeros(3, device=device)
            
            torch.distributed.broadcast(weights, src=0)
        else:
            weights = torch.tensor([0.333, 0.333, 0.334], device=device)
        return weights  

    def _normalize_stage1_feature(self, feature):
        """Normalize each patch across the channels of its DINOv2 layer group."""
        tokens = rearrange(feature, 'b c h w -> b (h w) c').contiguous()
        tokens = F.layer_norm(tokens, (self.fc_dim,), eps=1e-6)
        return rearrange(tokens, 'b (h w) c -> b c h w', h=feature.size(2)).contiguous()

    def forward(self, inputs):
        self.Backbone.eval()
        self.Backbone.requires_grad_(False)

        ipts, labs, ty, vi, seqL = inputs
        sils, rgb = ipts[0], ipts[1]
        del ipts
        parsing = sils[:,:,1:2]
        sils = sils[:,:,:1]

        rgb_chunks = torch.chunk(rgb, (rgb.size(1)//96)+1, dim=1)
        sils_chunks = torch.chunk(sils, (sils.size(1)//96)+1, dim=1)
        parsing_chunks = torch.chunk(parsing, (parsing.size(1)//96)+1, dim=1)
        loss_parsing_ce = []
        loss_sils_ce = []
        loss_human_recon = []
        loss_human_sils_ce = []
        loss_human_parsing_ce = []
        r = self.get_synced_weights()

        for _, rgb_img in enumerate(rgb_chunks):
            sils_5d = sils_chunks[_]
            parsing_5d = parsing_chunks[_]
            with torch.no_grad():
                n, s = rgb_img.shape[:2]
                rgb_4d = rearrange(rgb_img, 'n s c h w -> (n s) c h w').contiguous()
                x = self.preprocess(rgb_4d, self.image_size)

                sils_img = rearrange(sils_5d, 'n s c h w -> (n s) c h w').contiguous()
                sils_img = self.preprocess(sils_img, self.sils_size)

                parsing_img = rearrange(parsing_5d, 'n s c h w -> (n s) c h w').contiguous()
                parsing_img = self.preprocess(parsing_img, self.sils_size)

                backbone_out = self.Backbone(x, output_hidden_states=True)
                hidden_states = backbone_out.hidden_states
                outs = hidden_states[1:]

                outs = partial(nn.LayerNorm, eps=1e-6)(self.f4_dim*len(outs), elementwise_affine=False)(torch.concat(outs, dim=-1))[:,1:]
                outs = rearrange(outs.view(n, s, self.image_size//7, self.image_size//14, -1), 'n s h w c -> (n s) c h w').contiguous()                
                outs = list(torch.chunk(outs, self.total_layer_num, dim=1))
                outs = [torch.cat(outs[g::self.num_FPN], dim=1).contiguous()for g in range(self.num_FPN)]               
            
                sils_img = torch.round(sils_img).to(torch.long)
                parsing_img = (parsing_img * 255 // 42).to(torch.long)

            loss_parsing_ce_list = []
            loss_sils_ce_list = []

            loss_human_sils_ce_list = []
            loss_human_parsing_ce_list = []
            loss_human_recon_list = []

            for i in range(self.num_FPN):
                sils_branch_feat = self.Sils_Branch1_list[i](outs[i])
                sils_feat = self.Sils_Head_list[i](sils_branch_feat)
                if self.training:
                    loss_sils_ce_list.append(self.Cross_Entropy(torch.log(sils_feat).permute(0,2,3,1).contiguous().view(-1,self.sils_dim), sils_img.view(-1).detach()))
                sils_branch_feat = self.Sils_Branch2_list[i](sils_branch_feat.detach())
                sils_branch_feat = self._normalize_stage1_feature(sils_branch_feat)

                parsing_branch_feat = self.Parsing_Branch1_list[i](outs[i])
                parsing_feat = self.Parsing_Head_list[i](parsing_branch_feat)
                if self.training:
                    loss_parsing_ce_list.append(self.Cross_Entropy(torch.log(parsing_feat).permute(0,2,3,1).contiguous().view(-1,self.parsing_dim), parsing_img.view(-1).detach()))
                parsing_branch_feat = self.Parsing_Branch2_list[i](parsing_branch_feat.detach())
                parsing_branch_feat = self._normalize_stage1_feature(parsing_branch_feat)

                # Mix the original features with both decoded features at each patch.
                human_feat_i = outs[i].detach() * r[0] + sils_branch_feat * r[1] + parsing_branch_feat * r[2]
                human_feat_i = self._normalize_stage1_feature(human_feat_i)

                # Reuse the encoders and heads to supervise both tasks on the fused features.
                sils_feat_h = self.Sils_Head_list[i](self.Sils_Branch1_list[i](human_feat_i))
                parsing_feat_h = self.Parsing_Head_list[i](self.Parsing_Branch1_list[i](human_feat_i))

                if self.training:
                    loss_human_sils_ce_list.append(
                        self.Cross_Entropy(
                            torch.log(sils_feat_h).permute(0,2,3,1).contiguous().view(-1, self.sils_dim),
                            sils_img.view(-1).detach()
                        )
                    )
                    loss_human_parsing_ce_list.append(
                        self.Cross_Entropy(
                            torch.log(parsing_feat_h).permute(0,2,3,1).contiguous().view(-1, self.parsing_dim),
                            parsing_img.view(-1).detach()
                        )
                    )
                    # Reconstruct the original DINOv2 group from the normalized mixture.
                    loss_human_recon_list.append(F.l1_loss(human_feat_i, outs[i].detach()))

            if self.training:
                # Average over layer groups first, then give each temporal chunk equal weight.
                loss_sils_ce.append(torch.stack(loss_sils_ce_list).mean())
                loss_parsing_ce.append(torch.stack(loss_parsing_ce_list).mean())
                loss_human_recon.append(torch.stack(loss_human_recon_list).mean())

                loss_human_sils_ce.append(torch.stack(loss_human_sils_ce_list).mean())
                loss_human_parsing_ce.append(torch.stack(loss_human_parsing_ce_list).mean())

        if self.training:
            retval = {
                'training_feat': {
                    'sils_ce': torch.stack(loss_sils_ce).mean(),
                    'parsing_ce': torch.stack(loss_parsing_ce).mean(),

                    'human_sils_ce': torch.stack(loss_human_sils_ce).mean(),
                    'human_parsing_ce': torch.stack(loss_human_parsing_ce).mean(),
                    'human_recon': torch.stack(loss_human_recon).mean(),
                },
                'visual_summary': {},
                'inference_feat': {},
            }
        else:
            retval = {
                'training_feat': {},
                'visual_summary': {},
            }
        return retval
