/* Bare-metal LLM inference engine for stories260K (llama2.c format) */

#ifndef LLM_INFER_H
#define LLM_INFER_H

#include <stdint.h>

/* Transformer configuration (matches binary header) */
typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
} LLMConfig;

/* Weight pointers (into the embedded model data) */
typedef struct {
    const float *token_embedding_table; /* (vocab_size, dim) */
    const float *rms_att_weight;        /* (n_layers, dim) */
    const float *wq;                    /* (n_layers, dim, dim) */
    const float *wk;                    /* (n_layers, dim, kv_dim) */
    const float *wv;                    /* (n_layers, dim, kv_dim) */
    const float *wo;                    /* (n_layers, dim, dim) */
    const float *rms_ffn_weight;        /* (n_layers, dim) */
    const float *w1;                    /* (n_layers, hidden_dim, dim) */
    const float *w2;                    /* (n_layers, dim, hidden_dim) */
    const float *w3;                    /* (n_layers, hidden_dim, dim) */
    const float *rms_final_weight;      /* (dim,) */
    const float *wcls;                  /* shared with token_embedding */
} LLMWeights;

/* Runtime state buffers */
typedef struct {
    float *x;           /* (dim,) current activation */
    float *xb;          /* (dim,) residual branch */
    float *xb2;         /* (dim,) scratch */
    float *hb;          /* (hidden_dim,) ffn buffer */
    float *hb2;         /* (hidden_dim,) ffn buffer */
    float *q;           /* (dim,) query */
    float *att;         /* (n_heads, seq_len) attention scores */
    float *logits;      /* (vocab_size,) output logits */
    float *key_cache;   /* (n_layers, seq_len, kv_dim) */
    float *value_cache; /* (n_layers, seq_len, kv_dim) */
} LLMState;

/* Top-level model context */
typedef struct {
    LLMConfig config;
    LLMWeights weights;
    LLMState state;
    int8_t initialized;
} LLMModel;

/* Tokenizer context */
typedef struct {
    const unsigned char *data;
    unsigned int data_len;
    int vocab_size;
    char **vocab;
    int *vocab_offsets;
    int *vocab_lengths;
} Tokenizer;

/* API */
int  llm_init(LLMModel *model, const unsigned char *model_data, unsigned int model_len);
void llm_free(LLMModel *model);
float *llm_forward(LLMModel *model, int token, int pos);
int  llm_sample_greedy(const float *logits, int vocab_size);

int  tok_init(Tokenizer *tok, const unsigned char *data, unsigned int len);
const char *tok_decode(Tokenizer *tok, int token_id);
int  tok_encode(Tokenizer *tok, const char *text, int *out_tokens, int max_tokens);
void tok_free(Tokenizer *tok);

#endif /* LLM_INFER_H */
