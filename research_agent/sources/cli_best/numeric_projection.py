import torch
from torch import nn

class FeatureTokenizer(nn.Module):
    def __init__(self,vocab_sizes):
        super().__init__()
        self.vocab_sizes=vocab_sizes
        self.linear_layer = nn.Linear(26,208)
        self.numeric_norm = nn.BatchNorm1d(26)
        self.embedding_tables=nn.ModuleList([
            nn.Embedding(size+1,16,padding_idx=0) for size in vocab_sizes
            ])
        self.cat_norm = nn.BatchNorm1d(26 * 16)
        self.token_linear = nn.Linear(39,768)
        self.token_norm = nn.LayerNorm(768,eps=1e-3)
        nn.init.xavier_uniform_(self.linear_layer.weight)
        nn.init.xavier_uniform_(self.token_linear.weight)
    def forward(self,x_num,x_cat):
        log_numeric = torch.sign(x_num) * torch.log1p(torch.abs(x_num))
        numeric_input = torch.cat([x_num, log_numeric], dim=-1)
        projected = self.linear_layer(self.numeric_norm(numeric_input))
        num_emb = projected.reshape(-1, 13, 16)
        cat_emb = torch.stack(
            [self.embedding_tables[i](x_cat[:,i]) for i in range(len(self.vocab_sizes))],
            dim=1
        )
        cat_emb = self.cat_norm(cat_emb.flatten(1)).reshape(-1,26,16)
        x_proj=torch.cat([num_emb,cat_emb],dim=1)
        x_proj=x_proj.reshape(x_proj.shape[0],16,39)
        x_proj = self.token_linear(x_proj)
        tokens = self.token_norm(x_proj)
        return tokens

class RankMixerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty([16,768,3072]))
        self.W2 = nn.Parameter(torch.empty([16,3072,768]))
        self.bias1 = nn.Parameter(torch.zeros([16,3072]))
        self.bias2 = nn.Parameter(torch.zeros([16,768]))
        for i in range(16):
            nn.init.xavier_uniform_(self.W1[i],gain=0.1)
            nn.init.xavier_uniform_(self.W2[i],gain=0.1)
        self.add_norm = nn.LayerNorm(768, eps=1e-3)
        self.ffn_norm = nn.LayerNorm(768, eps=1e-3)
    def forward(self,tokens):
        heads = tokens.reshape(tokens.shape[0],16,16,-1)
        by_head = heads.permute(0,2,1,3)
        mixed = by_head.reshape(tokens.shape[0],16,-1)
        s = self.add_norm(mixed + tokens)
        h=torch.einsum("bth,thd->btd",s,self.W1)+self.bias1
        h=nn.GELU()(h)
        v=torch.einsum("btd,tdh->bth",h,self.W2)+self.bias2
        output = self.ffn_norm(v + s)
        return output

class RankMixer(nn.Module):
    def __init__(self,vocab_sizes):
        super().__init__()
        self.tokenizer = FeatureTokenizer(vocab_sizes)
        self.mixer_block_one = RankMixerBlock()
        self.mixer_block_two = RankMixerBlock()
        self.head = nn.Linear(768, 1)
    def forward(self,x_num,x_cat):
        tokens = self.tokenizer(x_num,x_cat)
        mixed_one = self.mixer_block_one(tokens)
        mixed_two = self.mixer_block_two(mixed_one)
        logits = self.head(mixed_two.mean(dim=1))
        return logits

if __name__ == "__main__":
    x_num = torch.rand(2048, 13)
    vocab_sizes = [128 + 16 * i for i in range(26)]
    x_cat = torch.stack(
        [torch.randint(1, size + 1, (x_num.shape[0],)) for size in vocab_sizes],
        dim=1,
    )
    test_model = RankMixer(vocab_sizes)
    test_logits = test_model(x_num[:32], x_cat[:32])
    print("Test logits shape:", tuple(test_logits.shape))
