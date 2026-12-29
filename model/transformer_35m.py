"""A readable, decoder-only transformer for next-token prediction.

This file defines the model, not its data loader or training loop. The input is
a batch of token IDs with shape [batch, time]. The output contains one score
per vocabulary token at each position: [batch, time, vocabulary].

Example::

    config = TransformerConfig(vocab_size=len(tokenizer))
    model = Transformer(config)
    logits, loss = model(input_ids, labels=input_ids)

The tokenizer's vocabulary size must match the token IDs in the .bin files.
Full logits have shape [batch, time, vocabulary]; with a large vocabulary they
can use substantial memory. Measure GPU memory before choosing a microbatch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class AttentionLayout:
    """CPU-planned boundaries for attention over unpadded tokens.

    ``token_indices`` indexes flattened [batch * time] storage. ``cu_seqlens``
    is contiguous int32 [segments + 1], starting at zero and ending at the
    number of selected tokens. For lengths (3, 2), it is [0, 3, 5].
    ``sequence_lengths`` and ``max_seqlen`` stay as Python metadata: deriving
    either from a CUDA tensor would force a device-to-host synchronization.
    The loader validates this contract before transferring tensors to CUDA.
    """

    token_indices: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    sequence_lengths: tuple[int, ...]

    def dense_mask(self, batch: int, time: int) -> Tensor:
        """Build a [batch, time, time] reference mask for CPU tests only."""
        segments = torch.repeat_interleave(
            torch.arange(len(self.sequence_lengths), device=self.token_indices.device),
            torch.tensor(self.sequence_lengths, device=self.token_indices.device),
            output_size=self.token_indices.numel(),
        )
        ids = segments.new_full((batch * time,), -1)
        ids.index_copy_(0, self.token_indices, segments)
        ids = ids.view(batch, time)
        return ids[:, :, None] == ids[:, None, :]


@dataclass(frozen=True)
class TransformerConfig:
    """Choose the model's size and attention layout.

    Args:
        vocab_size: Number of IDs in the saved tokenizer, including added tokens.
        d_model: Width of each token's hidden vector.
        n_layers: Number of attention + feed-forward blocks.
        n_heads: Number of query heads; 8 heads at width 512 means 64 values/head.
        n_kv_heads: Number of shared key/value heads. Fewer than n_heads is GQA.
        ffn_dim: Hidden width inside the SwiGLU feed-forward network.
        max_seq_len: Longest input this model accepts in one forward pass.
        rope_theta: Base used to make RoPE's rotation frequencies.
        norm_eps: Small constant preventing division by zero in RMSNorm.
        use_qk_norm: Normalize queries and keys per head before RoPE if True.
        initializer_range: Standard deviation for normal initialization of linear
            and embedding weights; default 0.02 follows the HF Llama implementation.
        initialization: normal preserves the historical rule; depth_scaled uses
            fan-in scaling with a further 1/sqrt(2*n_layers) on residual outputs.
            Embeddings retain initializer_range under either rule.
    """

    vocab_size: int
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4
    ffn_dim: int = 1408
    max_seq_len: int = 4096
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    use_qk_norm: bool = False
    initializer_range: float = 0.02
    initialization: str = "normal"
    readout_base_width: int | None = None

    def __post_init__(self) -> None:
        """Reject dimensions that cannot be reshaped into attention heads."""
        if self.readout_base_width is not None and self.readout_base_width <= 0:
            raise ValueError("readout_base_width must be positive")
        if self.initialization not in {"normal", "depth_scaled"}:
            raise ValueError("initialization must be normal or depth_scaled")
        if (isinstance(self.initializer_range, bool)
                or not math.isfinite(self.initializer_range) or self.initializer_range <= 0):
            raise ValueError("initializer_range must be finite and positive")
        if min(self.vocab_size, self.d_model, self.n_layers, self.n_heads,
               self.n_kv_heads, self.ffn_dim, self.max_seq_len) <= 0:
            raise ValueError("Vocabulary and model dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads for GQA")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("Head width must be even so RoPE can rotate pairs")
        if self.rope_theta <= 0 or self.norm_eps <= 0:
            raise ValueError("rope_theta and norm_eps must be positive")

    @property
    def head_dim(self) -> int:
        """Number of values belonging to one attention head."""
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    """Scale a vector by its root mean square, then learn one scale per value.

    Args:
        width: Size of the last dimension being normalized.
        eps: Positive number added inside the square root for stability.
    """

    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize the last dimension of ``x``, preserving its input dtype."""
        # Sum squares in float32 even when the model runs in bf16. This makes
        # the denominator more reliable without changing the model's interface.
        x_float = x.float()
        inverse_rms = torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * inverse_rms * self.weight).to(dtype=x.dtype)


def apply_rope(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    """Rotate pairs in query/key heads according to token positions.

    Args:
        x: Query or key tensor of shape [batch, heads, time, head_dim].
        cosine: Cached rotations, [batch, 1, time, head_dim // 2].
        sine: Cached rotations with the same shape as cosine. One lookup per
            forward is shared by queries, keys, and every layer.

    RoPE encodes position without adding a position vector to token embeddings.
    Each adjacent pair (a, b) becomes (a*cos-b*sin, a*sin+b*cos).
    """
    even, odd = x.float()[..., ::2], x.float()[..., 1::2]
    rotated = torch.stack((even * cosine - odd * sine,
                           even * sine + odd * cosine), dim=-1)
    return rotated.flatten(-2).to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):
    """Let each position read earlier positions, using grouped-query heads.

    Args:
        config: Head counts, head width, RoPE settings, and QK norm choice.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(config.d_model, config.n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * config.head_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps) if config.use_qk_norm else None
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps) if config.use_qk_norm else None

    def forward(
        self, x: Tensor, rotations: tuple[Tensor, Tensor],
        allowed: Tensor | None = None, layout: AttentionLayout | None = None,
    ) -> Tensor:
        """Return attention output with the same [batch, time, width] as ``x``.

        Args:
            x: Hidden token vectors, [batch, time, d_model].
            rotations: Cosine/sine lookups shared across all layers.
            allowed: Optional causal boolean [batch, 1, time, time] mask,
                prepared once by Transformer for the reference SDPA path.
            layout: Unpadding indices and independent sequence boundaries.
                CUDA uses FlashAttention; CPU uses the reference mask above.
        """
        batch, time, _ = x.shape
        # Split the last axis into heads, then move heads before time. With
        # the default 8 query and 4 KV heads, each KV head serves 2 Q heads.
        q = self.q_proj(x).view(batch, time, self.config.n_heads, self.config.head_dim)
        k = self.k_proj(x).view(batch, time, self.config.n_kv_heads, self.config.head_dim)
        v = self.v_proj(x).view(batch, time, self.config.n_kv_heads, self.config.head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q = apply_rope(q, *rotations)
        k = apply_rope(k, *rotations)

        if layout is not None and q.is_cuda:
            # Dense GRPO batches also run on the older PyTorch bundled with
            # vLLM. Only the packed CUDA path needs this newer API.
            from torch.nn.attention.varlen import varlen_attn
            # PyTorch 2.10's public varlen API calls FA2, including GQA with
            # fewer KV heads. No [batch, time, time] mask enters this kernel.
            def unpad(heads: Tensor) -> Tensor:
                flat = heads.transpose(1, 2).reshape(batch * time, heads.size(1), heads.size(-1))
                return flat.index_select(0, layout.token_indices)

            packed = varlen_attn(
                unpad(q), unpad(k), unpad(v),
                layout.cu_seqlens, layout.cu_seqlens,
                layout.max_seqlen, layout.max_seqlen, is_causal=True,
            )
            # Scatter back so residuals, shifted labels, and output shapes
            # remain unchanged. Padding queries never contribute to the loss.
            flat = packed.new_zeros(batch * time, self.config.n_heads, self.config.head_dim)
            attended = flat.index_copy(0, layout.token_indices, packed).view(batch, time, -1)
        else:
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed, is_causal=allowed is None,
                enable_gqa=self.config.n_heads != self.config.n_kv_heads,
            )
            attended = attended.transpose(1, 2).contiguous().view(batch, time, self.config.d_model)
        return self.out_proj(attended)


class SwiGLUFeedForward(nn.Module):
    """Transform each position independently using a gated hidden layer.

    Args:
        config: Input/output width and the wider intermediate ``ffn_dim``.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.ffn_dim, bias=False)
        self.up = nn.Linear(config.d_model, config.ffn_dim, bias=False)
        self.down = nn.Linear(config.ffn_dim, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Gate one expansion of ``x`` with another, then return to d_model."""
        # SiLU(gate) decides which expanded features can pass through. The
        # multiplication is elementwise, so token positions never mix here.
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    """One attention step and one feed-forward step, each with a residual path.

    Args:
        config: Sizes and attention choices shared by all model blocks.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLUFeedForward(config)

    def forward(
        self, x: Tensor, rotations: tuple[Tensor, Tensor], allowed: Tensor | None,
        layout: AttentionLayout | None,
    ) -> Tensor:
        """Refine hidden vectors while keeping their shape unchanged."""
        # A residual adds the old representation back after each sublayer. It
        # gives information and gradients a direct path across many blocks.
        x = x + self.attention(self.attention_norm(x), rotations, allowed, layout)
        return x + self.ffn(self.ffn_norm(x))


class Transformer(nn.Module):
    """Predict the next token from preceding tokens with a causal transformer.

    Args:
        config: Validated sizes and attention choices for this model.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)

        pairs = torch.arange(0, config.head_dim, 2, dtype=torch.float32)
        frequencies = config.rope_theta ** (-pairs / config.head_dim)
        angles = torch.arange(config.max_seq_len, dtype=torch.float32)[:, None] * frequencies
        # Derived tables move with the model but do not change checkpoint keys.
        self.register_buffer("rope_cosine", angles.cos(), persistent=False)
        self.register_buffer("rope_sine", angles.sin(), persistent=False)

        # Use the embedding matrix again for output scores (weight tying).
        # With our 32,768-token BPE and width 512, a separate output matrix
        # would add 16.78 million parameters without changing the output shape.
        if config.initialization == "normal":
            self.apply(self._init_weights)
        else:
            self._init_depth_scaled_weights()

    def _vocabulary_logits(self, hidden: Tensor) -> Tensor:
        """Project [..., width] to [..., vocab] with the shared embedding weights.

        Only the output scores scale. For the wide case, M=640/512 and the
        vocabulary scores are multiplied by 0.8 before cross-entropy.
        """
        scores = F.linear(hidden, self.token_embedding.weight)
        base = self.config.readout_base_width
        if base is None or base == self.config.d_model:
            return scores
        return scores * (base / self.config.d_model)

    def _init_depth_scaled_weights(self) -> None:
        """Initialize each matrix once, using its actual input width.

        There are two residual additions per block. Reducing each output
        projection's variance by 2*depth is intended to limit accumulated
        residual variance. FFN down has fan-in ffn_dim, not d_model.
        This is the aspect-ratio recipe, not full muP support.
        """
        for name, module in self.named_modules():
            if isinstance(module, nn.Embedding):
                std = self.config.initializer_range
            elif isinstance(module, nn.Linear):
                residual = name.endswith(("attention.out_proj", "ffn.down"))
                scale = 2 * self.config.n_layers if residual else 1
                std = 1 / math.sqrt(scale * module.in_features)
            else:
                continue  # Norms keep their constructor's unit scales.
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _init_weights(self, module: nn.Module) -> None:
        """Use the normal rule from HF Llama's SwiGLU transformer implementation.

        LlamaConfig.initializer_range defaults to 0.02; PreTrainedModel initializes
        linear and embedding weights with normal_(0,std). This is a documented
        implementation choice, not a universal SwiGLU-specific variance formula.
        RMSNorm keeps its unit scales. Tied vocabulary output shares the existing
        embedding, so it is not initialized a second time. No ReLU gain or extra
        depth-dependent residual scaling is applied.

        Reference: transformers v4.57.1, models/llama/configuration_llama.py and
        modeling_utils.py::PreTrainedModel._init_weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward_hidden(self, input_ids: Tensor, *, position_ids: Tensor | None = None,
                       attention_mask: Tensor | None = None,
                       attention_layout: AttentionLayout | None = None) -> Tensor:
        """Encode IDs [B,T] to final normalized features [B,T,D], without a head.

        Distillation projects only selected assistant positions in chunks. This
        shares the exact SFT encoder while avoiding a full [B,T,V] logit tensor
        and avoids computing an unused cross-entropy objective.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        batch, time = input_ids.shape
        if time == 0 or time > self.config.max_seq_len:
            raise ValueError(f"time must be between 1 and {self.config.max_seq_len}")
        if attention_layout is not None and attention_mask is not None:
            raise ValueError("Pass attention_layout or attention_mask, not both")
        if position_ids is None:
            position_ids = torch.arange(time, device=input_ids.device).expand(batch, -1)
        elif position_ids.shape != input_ids.shape:
            raise ValueError("position_ids must have shape [batch, time]")
        if attention_mask is not None:
            if attention_mask.shape != (batch, time, time) or attention_mask.dtype != torch.bool:
                raise ValueError("attention_mask must be boolean [batch, time, time]")

        rotations = (self.rope_cosine[position_ids][:, None], self.rope_sine[position_ids][:, None])
        if attention_layout is not None and not input_ids.is_cuda:
            attention_mask = attention_layout.dense_mask(batch, time)
        allowed = None
        if attention_mask is not None:
            # Only the reference/custom-mask path materializes causality, once
            # per forward. The CUDA varlen path uses the kernel's causal flag.
            causal = torch.ones(time, time, device=input_ids.device, dtype=torch.bool).tril()
            allowed = attention_mask[:, None] & causal[None, None]

        hidden = self.token_embedding(input_ids)
        for block in self.blocks:
            hidden = block(hidden, rotations, allowed, attention_layout)
        hidden = self.final_norm(hidden)
        return hidden

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        *,
        position_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        loss_chunk_size: int | None = None,
        attention_layout: AttentionLayout | None = None,
        valid_target_count: int | None = None,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Return ``(logits, loss)``; chunked loss returns ``(None, loss)``.

        Args:
            input_ids: Integer token IDs, [batch, time].
            labels: Optional target IDs, also [batch, time]. At position t the
                model predicts labels[t+1]; use -100 to ignore a target. For
                packed documents, ignore the first token of each new document
                so the previous document is not trained to predict it.
            position_ids: Optional positions [batch, time] for RoPE. Omit for
                ordinary 0..time-1 positions; reset them for document packing.
            attention_mask: Optional boolean [batch, time, time] mask. True
                permits attention. For isolated documents, set it True only
                when query and key belong to the same document.
            loss_chunk_size: If set, project this many positions at a time and
                checkpoint their cross-entropy. This avoids retaining the full
                [batch, time, vocab] logits during training, at the cost of
                recomputing each output chunk in backward. Requires labels.
            attention_layout: Loader-validated sequence boundaries, mutually
                exclusive with attention_mask. Uses varlen FlashAttention on
                CUDA bf16/fp16 and a dense reference on CPU.
            valid_target_count: CPU-computed count of labels[:, 1:] != -100.
                The loader supplies this to avoid a scalar CUDA read during
                chunked loss. Other callers can omit it for checked counting.

        For a sequence [A, B, C], losses compare predictions after A with B,
        and after B with C. The prediction after C has no target here.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        batch, time = input_ids.shape
        if labels is not None and (labels.shape != input_ids.shape or time < 2):
            raise ValueError("labels must match input_ids and need at least 2 tokens")
        if loss_chunk_size is not None and (loss_chunk_size <= 0 or labels is None):
            raise ValueError("loss_chunk_size must be positive and requires labels")
        if valid_target_count is not None and (labels is None or valid_target_count <= 0):
            raise ValueError("valid_target_count must be positive and requires labels")
        hidden = self.forward_hidden(input_ids, position_ids=position_ids,
                                     attention_mask=attention_mask, attention_layout=attention_layout)
        if loss_chunk_size is not None:
            targets = labels[:, 1:]
            valid_count = valid_target_count
            if valid_count is None:
                # Interactive callers retain validation; training already
                # counted and checked these targets on CPU in make_batch.
                valid_count = int(targets.ne(-100).sum())
                if valid_count == 0:
                    raise ValueError("At least one next-token target must be unmasked")

            def chunk_loss(chunk_hidden: Tensor, chunk_targets: Tensor) -> Tensor:
                """Sum loss before dividing, so chunk boundaries cannot change it."""
                scores = self._vocabulary_logits(chunk_hidden)
                return F.cross_entropy(
                    scores.reshape(-1, self.config.vocab_size),
                    chunk_targets.reshape(-1), ignore_index=-100, reduction="sum",
                )

            total_loss = hidden.new_zeros(())
            for start in range(0, time - 1, loss_chunk_size):
                stop = min(start + loss_chunk_size, time - 1)
                # Checkpoint recomputes this vocabulary projection in backward.
                # Only one small [batch, chunk, vocab] matrix is live at a time.
                # Projection/CE contain no randomness, so saving/restoring RNG
                # per chunk is unnecessary. Re-enable it if dropout is added.
                total_loss = total_loss + checkpoint(
                    chunk_loss, hidden[:, start:stop], targets[:, start:stop],
                    use_reentrant=False, preserve_rng_state=False,
                )
            return None, total_loss / valid_count
        logits = self._vocabulary_logits(hidden)

        loss = None
        if labels is not None:
            # Shift only the loss targets, not the model inputs. Contiguous()
            # makes reshape work after slicing away the unmatched positions.
            predicted = logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size)
            targets = labels[:, 1:].contiguous().view(-1)
            loss = F.cross_entropy(predicted, targets, ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids: Tensor, max_new_tokens: int) -> Tensor:
        """Greedily append tokens, choosing the highest-scoring ID each time.

        Args:
            input_ids: Starting prompt, [batch, time].
            max_new_tokens: Number of tokens to append. This basic teaching
                method recomputes the context each time; it has no KV cache.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a nonempty [batch, time] tensor")
        result = input_ids
        for _ in range(max_new_tokens):
            # The model only accepts max_seq_len tokens, so an overlong prompt
            # keeps its most recent context for the next prediction.
            context = result[:, -self.config.max_seq_len:]
            logits, _ = self(context)
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            result = torch.cat((result, next_id), dim=1)
        return result
