/* stories260K LLM on Alif E8 - Interactive Classification Demo
 *
 * Runs Karpathy's stories260K tiny LLM (260K params) on the E8 board.
 * Uses BPE tokenizer for proper text encoding/decoding.
 * Interactive mode: accepts prompts via UART, prints READY>/DONE> markers.
 */

#include "RTE_Components.h"
#include CMSIS_device_header
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(RTE_CMSIS_Compiler_STDOUT_Custom)
#include "retarget_stdout.h"
#include <retarget_init.h>
#endif

#if defined(RTE_CMSIS_Compiler_STDIN_Custom)
#include "retarget_stdin.h"
#include <retarget_init.h>
#endif

#include "llm_infer.h"
#include "model_data.h"
#include "tokenizer_data.h"

/* SysTick timing for performance measurement */
static volatile uint32_t systick_count = 0;

void SysTick_Handler(void)
{
    systick_count++;
}

static uint32_t get_ticks(void)
{
    return systick_count;
}

static float ticks_to_ms(uint32_t ticks)
{
    /* SysTick fires every 100ms (SystemCoreClock/10) on HE core */
    return (float)ticks * 100.0f;
}

/* ------------------------------------------------------------------ */
/* Generate text from a prompt using BPE tokenizer                     */
/* Returns a dynamically allocated string, must be freed by caller     */
/* ------------------------------------------------------------------ */
static char* generate(LLMModel *model, Tokenizer *tok,
                      const char *prompt, int max_new_tokens,
                      uint32_t *total_ms, float *ms_per_token)
{
    int tokens[64];
    int n_tokens = tok_encode(tok, prompt, tokens, 64);

    if (n_tokens == 0) {
        printf("[ERROR] Tokenizer produced 0 tokens for prompt\r\n");
        if (total_ms) *total_ms = 0;
        if (ms_per_token) *ms_per_token = 0;
        return NULL;
    }

    /* Prefill: process all prompt tokens */
    uint32_t t0 = get_ticks();
    float *logits = NULL;
    for (int i = 0; i < n_tokens; i++) {
        logits = llm_forward(model, tokens[i], i);
    }
    uint32_t t_prefill = get_ticks() - t0;

    /* Decode: generate new tokens one at a time */
    t0 = get_ticks();
    int generated = 0;

    /* Estimate output buffer size */
    int buf_size = max_new_tokens * 16 + 1; /* worst case: each token is multi-byte */
    char *output_buf = (char *)malloc(buf_size);
    if (output_buf == NULL) {
        if (total_ms) *total_ms = 0;
        if (ms_per_token) *ms_per_token = 0;
        return NULL;
    }
    int output_pos = 0;

    for (int i = 0; i < max_new_tokens; i++) {
        int next = llm_sample_greedy(logits, model->config.vocab_size);

        /* Stop on end-of-text tokens:
         * token 0 = empty, token 1 = <unk>, token 2 = </s> */
        if (next == 0 || next == 1 || next == 2) break;

        /* Decode token to string and append to output */
        const char *piece = tok_decode(tok, next);
        if (piece) {
            int piece_len = (int)strlen(piece);
            if (output_pos + piece_len < buf_size - 1) {
                memcpy(output_buf + output_pos, piece, piece_len);
                output_pos += piece_len;
            }
        }

        logits = llm_forward(model, next, n_tokens + generated);
        generated++;
    }
    output_buf[output_pos] = '\0';
    uint32_t t_decode = get_ticks() - t0;

    if (total_ms) *total_ms = t_prefill + t_decode;
    if (ms_per_token) *ms_per_token = generated > 0 ? ticks_to_ms(t_decode) / generated : 0;

    return output_buf;
}

/* ------------------------------------------------------------------ */
/* Read a line from stdin                                              */
/* ------------------------------------------------------------------ */
static void read_line(char *buffer, int max_len) {
    int i = 0;
    int c;
    while (1) {
        c = getchar();
        if (c == EOF) continue;

        if (c == '\r' || c == '\n') {
            buffer[i] = '\0';
            printf("\r\n");
            return;
        } else if (c == 8 || c == 127) { /* Backspace or Delete */
            if (i > 0) {
                i--;
                buffer[i] = '\0';
                printf("\b \b");
            }
        } else if (i < max_len - 1) {
            buffer[i++] = (char)c;
            buffer[i] = '\0';
            printf("%c", c);
        }
    }
}


/* ------------------------------------------------------------------ */
/* Main entry point                                                    */
/* ------------------------------------------------------------------ */
int main(void)
{
#if defined(RTE_CMSIS_Compiler_STDOUT_Custom)
    if (stdout_init() != 0) {
        while (1) { __WFI(); }
    }
#endif
#if defined(RTE_CMSIS_Compiler_STDIN_Custom)
    if (stdin_init() != 0) {
        while (1) { __WFI(); }
    }
#endif

    /* SysTick at 10 Hz for timing (100ms resolution) */
    SysTick_Config(SystemCoreClock / 10);

    printf("\r\n");
    printf("============================================\r\n");
    printf(" stories260K LLM - Alif E8 Board\r\n");
    printf(" Object Classification Demo\r\n");
    printf("============================================\r\n");
    printf("Model: 260K params, dim=64, 5 layers\r\n");
    printf("Tokenizer: 512 tokens (BPE)\r\n\r\n");

    /* Initialize model */
    printf("[MAIN] Initializing model...\r\n");
    LLMModel model;
    if (llm_init(&model, model_data, model_data_len) != 0) {
        printf("[MAIN] FATAL: Model init failed!\r\n");
        while (1) { __WFI(); }
    }
    printf("[MAIN] Model initialized OK\r\n");

    /* Initialize BPE tokenizer */
    printf("[MAIN] Initializing tokenizer...\r\n");
    Tokenizer tok;
    tok_init(&tok, tokenizer_data, tokenizer_data_len);
    printf("[MAIN] Tokenizer initialized OK\r\n\r\n");

    printf("============================================\r\n");
    printf(" Interactive Classification Mode\r\n");
    printf("============================================\r\n\r\n");

    char input_buffer[256];
    char prompt_buffer[512];
    uint32_t total_ms = 0;
    float ms_per_token = 0;

    while (1) {
        printf("READY>\r\n");
        printf("Enter prompt: ");
        read_line(input_buffer, sizeof(input_buffer));

        /* Construct the classification prompt */
        snprintf(prompt_buffer, sizeof(prompt_buffer), "A %s is a", input_buffer);

        printf("Classifying '%s'...\r\n", input_buffer);
        printf("Output: ");
        char *generated_text = generate(&model, &tok, prompt_buffer, 50,
                                        &total_ms, &ms_per_token);
        if (generated_text) {
            printf("%s", generated_text);
            free(generated_text);
        } else {
            printf("[ERROR] Generation failed.\r\n");
        }

        printf("\r\n");
        printf("(%.0f ms total, %.1f ms/token)\r\n",
               ticks_to_ms(total_ms), ms_per_token);
        printf("DONE>\r\n\r\n");
    }

    /* Unreachable */
    llm_free(&model);
    tok_free(&tok);

    return 0;
}
