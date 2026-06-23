/* Bare-metal LLM inference engine for stories260K (llama2.c format)
 * Ported from karpathy/llama2.c run.c to bare-metal ARM Cortex-M55
 */

#include "llm_infer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ------------------------------------------------------------------ */
/* Utility: copy const float* with stride handling                     */
/* ------------------------------------------------------------------ */
static inline void copy_dim(float *dst, const float *src, int n)
{
    memcpy(dst, src, n * sizeof(float));
}

/* ------------------------------------------------------------------ */
/* RMS Normalization                                                   */
/* ------------------------------------------------------------------ */
static void rmsnorm(float *o, const float *x, const float *weight, int size)
{
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

/* ------------------------------------------------------------------ */
/* Softmax                                                             */
/* ------------------------------------------------------------------ */
static void softmax(float *x, int size)
{
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/* ------------------------------------------------------------------ */
/* Matrix-vector multiply: W(d,n) @ x(n,) -> xout(d,)                 */
/* ------------------------------------------------------------------ */
static void matmul(float *xout, const float *x, const float *w, int n, int d)
{
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        const float *row = w + (unsigned long long)i * n;
        for (int j = 0; j < n; j++) {
            val += row[j] * x[j];
        }
        xout[i] = val;
    }
}

/* ------------------------------------------------------------------ */
/* Model initialization                                                */
/* ------------------------------------------------------------------ */
int llm_init(LLMModel *model, const unsigned char *model_data, unsigned int model_len)
{
    memset(model, 0, sizeof(LLMModel));

    if (model_len < sizeof(LLMConfig)) {
        printf("[LLM] Error: model data too small for header\r\n");
        return -1;
    }

    /* Parse config header */
    memcpy(&model->config, model_data, sizeof(LLMConfig));
    LLMConfig *c = &model->config;

    printf("[LLM] Config: dim=%d hidden=%d layers=%d heads=%d kv=%d vocab=%d seq=%d\r\n",
           c->dim, c->hidden_dim, c->n_layers, c->n_heads,
           c->n_kv_heads, c->vocab_size, c->seq_len);

    /* Shared weights: positive vocab_size means wcls == token_embedding */
    int shared_weights = (c->vocab_size > 0) ? 1 : 0;
    if (c->vocab_size < 0) c->vocab_size = -c->vocab_size;

    int head_size = c->dim / c->n_heads;
    int kv_dim = (c->dim * c->n_kv_heads) / c->n_heads;
    (void)head_size;

    /* Map weight pointers into the embedded data */
    const float *ptr = (const float *)(model_data + sizeof(LLMConfig));
    LLMWeights *w = &model->weights;

    w->token_embedding_table = ptr;  ptr += (unsigned long long)c->vocab_size * c->dim;
    w->rms_att_weight        = ptr;  ptr += (unsigned long long)c->n_layers * c->dim;
    w->wq                    = ptr;  ptr += (unsigned long long)c->n_layers * c->dim * c->dim;
    w->wk                    = ptr;  ptr += (unsigned long long)c->n_layers * c->dim * kv_dim;
    w->wv                    = ptr;  ptr += (unsigned long long)c->n_layers * c->dim * kv_dim;
    w->wo                    = ptr;  ptr += (unsigned long long)c->n_layers * c->dim * c->dim;
    w->rms_ffn_weight        = ptr;  ptr += (unsigned long long)c->n_layers * c->dim;
    w->w1                    = ptr;  ptr += (unsigned long long)c->n_layers * c->dim * c->hidden_dim;
    w->w2                    = ptr;  ptr += (unsigned long long)c->n_layers * c->hidden_dim * c->dim;
    w->w3                    = ptr;  ptr += (unsigned long long)c->n_layers * c->dim * c->hidden_dim;
    w->rms_final_weight      = ptr;  ptr += c->dim;
    /* Skip RoPE frequency tables (seq_len * head_size floats) */
    ptr += (unsigned long long)c->seq_len * head_size;
    w->wcls = shared_weights ? w->token_embedding_table : ptr;

    printf("[LLM] Weights mapped. shared_weights=%d\r\n", shared_weights);
    printf("[LLM] Allocating state buffers...\r\n");

    /* Allocate all runtime state in SRAM0 (8MB) to avoid DTCM pressure.
     * Layout: working buffers first, then KV cache. */
    LLMState *s = &model->state;
    #define SRAM0_BASE_ADDR 0x02000000UL
    unsigned char *sram = (unsigned char *)SRAM0_BASE_ADDR;
    unsigned int off = 0;

    s->x   = (float *)(sram + off); off += c->dim * sizeof(float);
    s->xb  = (float *)(sram + off); off += c->dim * sizeof(float);
    s->xb2 = (float *)(sram + off); off += c->dim * sizeof(float);
    s->hb  = (float *)(sram + off); off += c->hidden_dim * sizeof(float);
    s->hb2 = (float *)(sram + off); off += c->hidden_dim * sizeof(float);
    s->q   = (float *)(sram + off); off += c->dim * sizeof(float);
    s->att = (float *)(sram + off); off += (unsigned long long)c->n_heads * c->seq_len * sizeof(float);
    s->logits = (float *)(sram + off); off += c->vocab_size * sizeof(float);
    /* Align to float boundary */
    off = (off + 3) & ~3U;

    /* KV cache follows working buffers in SRAM0 */
    unsigned long long kv_total = (unsigned long long)c->n_layers * c->seq_len * kv_dim;
    unsigned long long kv_bytes = kv_total * sizeof(float);
    s->key_cache   = (float *)(sram + off); off += kv_bytes;
    s->value_cache = (float *)(sram + off); off += kv_bytes;

    /* Zero all allocated memory */
    memset((void *)SRAM0_BASE_ADDR, 0, off);

    printf("[LLM] SRAM0 usage: %lu bytes (%lu KB)\r\n",
           (unsigned long)off, (unsigned long)(off / 1024));
    printf("[LLM] KV cache: %lu bytes (%lu KB)\r\n",
           (unsigned long)(kv_bytes * 2), (unsigned long)(kv_bytes * 2 / 1024));

    model->initialized = 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Free model resources                                                */
/* ------------------------------------------------------------------ */
void llm_free(LLMModel *model)
{
    /* All buffers are in SRAM0 (static placement), nothing to free */
    LLMState *s = &model->state;
    s->x = s->xb = s->xb2 = NULL;
    s->hb = s->hb2 = NULL;
    s->q = s->att = s->logits = NULL;
    s->key_cache = s->value_cache = NULL;
    model->initialized = 0;
}

/* ------------------------------------------------------------------ */
/* Forward pass: run transformer for one token at position pos          */
/* Returns pointer to logits (vocab_size floats)                       */
/* ------------------------------------------------------------------ */
float *llm_forward(LLMModel *model, int token, int pos)
{
    LLMConfig *p = &model->config;
    LLMWeights *w = &model->weights;
    LLMState *s = &model->state;

    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    float *x = s->x;

    /* Copy token embedding into x */
    copy_dim(x, w->token_embedding_table + (unsigned long long)token * dim, dim);

    /* Forward all layers */
    for (int l = 0; l < p->n_layers; l++) {

        /* Attention RMSNorm */
        rmsnorm(s->xb, x, w->rms_att_weight + (unsigned long long)l * dim, dim);

        /* KV cache pointers for this layer/position */
        int loff = (unsigned long long)l * p->seq_len * kv_dim;
        float *k_out = s->key_cache + loff + (unsigned long long)pos * kv_dim;
        float *v_out = s->value_cache + loff + (unsigned long long)pos * kv_dim;

        /* QKV matmuls */
        matmul(s->q,  s->xb, w->wq + (unsigned long long)l * dim * dim, dim, dim);
        matmul(k_out, s->xb, w->wk + (unsigned long long)l * dim * kv_dim, dim, kv_dim);
        matmul(v_out, s->xb, w->wv + (unsigned long long)l * dim * kv_dim, dim, kv_dim);

        /* RoPE: rotate q and k in place */
        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);
            float val = (float)pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            float q0 = s->q[i];
            float q1 = s->q[i + 1];
            s->q[i]     = q0 * fcr - q1 * fci;
            s->q[i + 1] = q0 * fci + q1 * fcr;
            if (i < kv_dim) {
                float k0 = k_out[i];
                float k1 = k_out[i + 1];
                k_out[i]     = k0 * fcr - k1 * fci;
                k_out[i + 1] = k0 * fci + k1 * fcr;
            }
        }

        /* Multi-head attention */
        for (int h = 0; h < p->n_heads; h++) {
            float *q_h = s->q + h * head_size;
            float *att_h = s->att + (unsigned long long)h * p->seq_len;

            /* Compute attention scores for all positions up to pos */
            for (int t = 0; t <= pos; t++) {
                float *k_t = s->key_cache + loff + (unsigned long long)t * kv_dim;
                /* Map head h to kv head (for GQA) */
                int kv_h = h / kv_mul;
                float *k_h = k_t + kv_h * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q_h[i] * k_h[i];
                }
                score /= sqrtf((float)head_size);
                att_h[t] = score;
            }

            /* Softmax over positions 0..pos */
            softmax(att_h, pos + 1);

            /* Weighted sum of values */
            float *out_h = s->xb + h * head_size;
            memset(out_h, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *v_t = s->value_cache + loff + (unsigned long long)t * kv_dim;
                int kv_h = h / kv_mul;
                float *v_h = v_t + kv_h * head_size;
                float a = att_h[t];
                for (int i = 0; i < head_size; i++) {
                    out_h[i] += a * v_h[i];
                }
            }
        }

        /* Output projection */
        matmul(s->xb2, s->xb, w->wo + (unsigned long long)l * dim * dim, dim, dim);

        /* Residual connection */
        for (int i = 0; i < dim; i++) x[i] += s->xb2[i];

        /* FFN RMSNorm */
        rmsnorm(s->xb, x, w->rms_ffn_weight + (unsigned long long)l * dim, dim);

        /* SwiGLU FFN: w1 (gate), w3 (up) */
        matmul(s->hb,  s->xb, w->w1 + (unsigned long long)l * dim * hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + (unsigned long long)l * dim * hidden_dim, dim, hidden_dim);

        /* SiLU activation on hb, element-wise multiply with hb2 */
        for (int i = 0; i < hidden_dim; i++) {
            float silu = s->hb[i] / (1.0f + expf(-s->hb[i]));
            s->hb[i] = silu * s->hb2[i];
        }

        /* Down projection */
        matmul(s->xb, s->hb, w->w2 + (unsigned long long)l * hidden_dim * dim, hidden_dim, dim);

        /* Residual connection */
        for (int i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    /* Final RMSNorm */
    rmsnorm(s->x, x, w->rms_final_weight, dim);

    /* Classifier (shared with embedding) */
    matmul(s->logits, s->x, w->wcls, dim, p->vocab_size);

    return s->logits;
}

/* ------------------------------------------------------------------ */
/* Greedy sampling: return argmax                                      */
/* ------------------------------------------------------------------ */
int llm_sample_greedy(const float *logits, int vocab_size)
{
    int best = 0;
    float best_val = logits[0];
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best = i;
        }
    }
    return best;
}

/* ================================================================== */
/* Tokenizer (BPE from tok512.bin)                                     */
/* ================================================================== */

int tok_init(Tokenizer *tok, const unsigned char *data, unsigned int len)
{
    memset(tok, 0, sizeof(Tokenizer));
    tok->data = data;
    tok->data_len = len;

    /* tok512.bin format (from llama2.c):
     *   int max_token_length
     *   for each token:
     *     float score
     *     int len
     *     char str[len]
     */

    /* Parse: first int32 is max_token_length */
    if (len < 4) return -1;
    int max_token_len;
    memcpy(&max_token_len, data, 4);

    /* Count tokens and allocate */
    int count = 0;
    unsigned int offset = 4;
    while (offset + 8 <= len) {
        /* Skip score (float32) */
        offset += 4;
        /* Read string length */
        int slen;
        memcpy(&slen, data + offset, 4);
        offset += 4;
        if (slen < 0 || offset + slen > len) break;
        offset += slen;
        count++;
    }

    tok->vocab_size = count;
    tok->vocab = (char **)calloc(count, sizeof(char *));
    tok->vocab_offsets = (int *)calloc(count, sizeof(int));
    tok->vocab_lengths = (int *)calloc(count, sizeof(int));
    if (!tok->vocab || !tok->vocab_offsets || !tok->vocab_lengths) {
        printf("[TOK] Error: alloc failed for %d tokens\r\n", count);
        return -1;
    }

    /* Second pass: extract tokens */
    offset = 4;
    for (int i = 0; i < count && offset + 8 <= len; i++) {
        offset += 4; /* skip score */
        int slen;
        memcpy(&slen, data + offset, 4);
        offset += 4;
        if (slen < 0 || offset + slen > len) break;
        tok->vocab_offsets[i] = offset;
        tok->vocab_lengths[i] = slen;
        tok->vocab[i] = NULL; /* lazy decode */
        offset += slen;
    }

    (void)max_token_len;

    /* Pre-cache all vocab strings for fast encode lookups */
    for (int i = 0; i < count; i++) {
        tok_decode(tok, i);
    }

    printf("[TOK] Loaded %d tokens\r\n", count);
    return 0;
}

const char *tok_decode(Tokenizer *tok, int token_id)
{
    if (token_id < 0 || token_id >= tok->vocab_size) return "<?>";
    if (!tok->vocab[token_id]) {
        /* Lazy allocate and decode */
        int off = tok->vocab_offsets[token_id];
        int slen = tok->vocab_lengths[token_id];
        char *s = (char *)malloc(slen + 1);
        if (!s) return "<?>";
        memcpy(s, tok->data + off, slen);
        s[slen] = '\0';
        tok->vocab[token_id] = s;
    }
    return tok->vocab[token_id];
}

int tok_encode(Tokenizer *tok, const char *text,
              int *out_tokens, int max_tokens)
{
    int n = 0;
    const char *p = text;
    while (*p && n < max_tokens) {
        int best_id = -1;
        int best_len = 0;
        int remaining = (int)strlen(p);

        for (int i = 0; i < tok->vocab_size; i++) {
            const char *v = tok->vocab[i];
            if (!v) continue;
            int vlen = tok->vocab_lengths[i];
            if (vlen > 0 && vlen <= remaining &&
                vlen > best_len && memcmp(p, v, vlen) == 0) {
                best_id = i;
                best_len = vlen;
            }
        }
        if (best_id < 0) {
            /* No match -- skip one byte */
            p++;
            continue;
        }
        out_tokens[n++] = best_id;
        p += best_len;
    }
    return n;
}

void tok_free(Tokenizer *tok)
{
    if (tok->vocab) {
        for (int i = 0; i < tok->vocab_size; i++) {
            if (tok->vocab[i]) free(tok->vocab[i]);
        }
        free(tok->vocab);
    }
    if (tok->vocab_offsets) free(tok->vocab_offsets);
    if (tok->vocab_lengths) free(tok->vocab_lengths);
    memset(tok, 0, sizeof(Tokenizer));
}
