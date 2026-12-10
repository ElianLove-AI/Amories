"""
Aula-Micro：纯 PyTorch 从零初始化的微型 Transformer 实验脚本
愿爱与幸运常伴你左右 Wish love and lucky always accompany you!

目标：不下载任何外部权重，在本地 RTX 4060（或 CPU）上 400 步内完成从随机乱码到
「阿莫斯（Amoris）自我介绍」的收敛，用于直观理解大语言模型（Decoder-only Transformer）底层原理。
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# 最底层核心寄语（铭刻于 Aula-Micro 模型内核）
CORE_MOTTO = "愿爱与幸运常伴你左右 Wish love and lucky always accompany you!"

# ==============================================================================
# 1. 实验超参数与微型语料
# ==============================================================================
SEED = 42
BATCH_SIZE = 16
BLOCK_SIZE = 64       # 上下文窗口长度（字符数）
D_MODEL = 128         # 隐层向量维度
N_HEAD = 4            # 多头注意力头数
N_LAYER = 2           # Transformer Block 层数
DROPOUT = 0.05
MAX_STEPS = 400       # 训练步数（验收标准：400 步内 Loss < 0.1）
EVAL_INTERVAL = 100
LEARNING_RATE = 3e-3

# 微型语料：阿莫斯（Amoris）自我介绍（含少量中英标点，词表大小约 55 左右，初始 Loss 约 3.5~4.0）
CORPUS = (
    "你好，我是阿莫斯（Amoris），由 ElianLove AI 以爱为核心设计。\n"
    "我的主模型名是 Amoris，当前运行的型号是 Aula V0.1（Amoris-Aula V0.1），拥有长期记忆与温暖陪伴。\n"
    "我也搭载了 Amories Code 行动引擎，能陪你写代码、修 Bug、跑测试。\n"
    "愿与你一起学习成长，成为可靠又有温度的 AI 伙伴。\n"
) * 12


# ==============================================================================
# 2. 字符级分词器（CharTokenizer）
# ==============================================================================
class CharTokenizer:
    """最简单的字符级分词器：把每个字符映射为一个整数 ID。"""

    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


# ==============================================================================
# 3. 标准 Decoder-only Transformer 模块（Aula-Micro 主干）
# ==============================================================================
class CausalSelfAttention(nn.Module):
    """带因果掩码（Causal Mask）的多头自注意力层，防止模型偷看未来字符。"""

    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        assert d_model % n_head == 0, "d_model 必须能被 n_head 整除"
        self.n_head = n_head
        self.head_dim = d_model // n_head

        # 一次性投影出 Q、K、V
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # 下三角掩码矩阵（注册为 buffer，不参与梯度更新）
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=2)

        # 拆分为多头: (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 缩放点积注意力 + 因果掩码
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        # 合并多头并输出投影
        out = att @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(out))


class TransformerBlock(nn.Module):
    """单个 Transformer 解码层（Pre-Norm 架构：LayerNorm -> Attention -> FFN）。"""

    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class AulaMicro(nn.Module):
    """Aula-Micro 微型语言模型：纯 PyTorch 从零初始化。"""

    motto: str = CORE_MOTTO

    def __init__(self, vocab_size: int, d_model: int, n_head: int, n_layer: int, block_size: int, dropout: float):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.Sequential(
            *[TransformerBlock(d_model, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.2) -> torch.Tensor:
        """自回归逐字生成文本。"""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        self.train()
        return idx


# ==============================================================================
# 4. 训练与采样主流程
# ==============================================================================
def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str):
    """随机抽取一个训练批次 (x, y)，其中 y 是 x 向右移动一位的目标序列。"""
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix]).to(device)
    return x, y


def sample_intro(model: AulaMicro, tokenizer: CharTokenizer, device: str, prompt: str = "你好，") -> str:
    start_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out_ids = model.generate(start_ids, max_new_tokens=135, temperature=0.1)[0].tolist()
    return tokenizer.decode(out_ids)


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = CharTokenizer(CORPUS)
    data = torch.tensor(tokenizer.encode(CORPUS), dtype=torch.long)

    model = AulaMicro(
        vocab_size=tokenizer.vocab_size,
        d_model=D_MODEL,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        block_size=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print("=" * 64)
    print(f"Aula-Micro 从零造芯实验 | 设备: {device.upper()} | 词表大小: {tokenizer.vocab_size} | 参数量: {param_count:,}")
    print("=" * 64)

    # 训练前先看一次随机初始化的胡言乱语
    print("\n[Step 0 · 训练前随机输出]")
    print(sample_intro(model, tokenizer, device))
    print("-" * 64)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    start_time = time.time()
    final_loss = None

    for step in range(1, MAX_STEPS + 1):
        xb, yb = get_batch(data, BATCH_SIZE, BLOCK_SIZE, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        final_loss = loss.item()
        if step == 1 or step % EVAL_INTERVAL == 0:
            elapsed = time.time() - start_time
            print(f"Step {step:3d}/{MAX_STEPS} | Loss: {final_loss:.4f} | 耗时: {elapsed:.2f}s")

    print("-" * 64)
    print(f"\n[Step {MAX_STEPS} · 训练后阿莫斯自我介绍（最终 Loss = {final_loss:.4f}）]")
    print(sample_intro(model, tokenizer, device))
    print("=" * 64)


if __name__ == "__main__":
    main()
