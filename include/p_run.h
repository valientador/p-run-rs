#ifndef P_RUN_H
#define P_RUN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_run_model p_run_model;
typedef struct p_run_session p_run_session;
typedef struct p_run_stream p_run_stream;

typedef struct {
    uint32_t steps;
    float speed;
    uint64_t seed;
    uint32_t threads;
} p_run_options;

typedef struct {
    float *samples;
    size_t len;
    uint32_t sample_rate;
} p_run_pcm;

typedef struct {
    const float *samples;
    size_t len;
    uint32_t sample_rate;
} p_run_pcm_view;

typedef struct {
    const float *samples;
    size_t len;
    uint32_t sample_rate;
    uint32_t chunk_index;
    uint32_t pause_ms;
    uint32_t is_last;
} p_run_stream_chunk;

/* Copies a complete PRK (.prk) model file and returns NULL on failure. */
p_run_model *p_run_init(const uint8_t *bytes, size_t len);

/* Allocate a transfer buffer. Release it or pass ownership to p_run_init_owned. */
uint8_t *p_run_alloc(size_t len);
void p_run_free_bytes(uint8_t *bytes, size_t len);
p_run_model *p_run_init_owned(uint8_t *bytes, size_t len);

/* Strings are UTF-8. Pass NULL options for defaults and an empty PCM output.
   Returns 0 on success, 1 on invalid input or synthesis error, 2 on internal failure. */
int32_t p_run_synthesize_pcm(const p_run_model *model, const char *text,
                             const char *language, const char *voice,
                             const p_run_options *options, p_run_pcm *out);
void p_run_free_pcm(p_run_pcm *pcm);
void p_run_free(p_run_model *model);

/* Model capability queries. Return 0 when model is NULL. */
uint32_t p_run_model_sample_rate(const p_run_model *model);
int32_t p_run_model_supports_w4a8(const p_run_model *model);
uint32_t p_run_model_voice_count(const p_run_model *model);
/* Writes UTF-8 NUL-terminated voice name into buf (up to cap bytes) and returns
   byte length excluding NUL (or 0 if model is NULL or index is out of range). */
size_t p_run_model_voice_name(const p_run_model *model, uint32_t index,
                              char *buf, size_t cap);
/* Writes UTF-8 NUL-terminated architecture identifier ("supertonic-3" or "holos-v1")
   into buf (up to cap bytes) and returns byte length excluding NUL (0 if model is NULL). */
size_t p_run_model_architecture(const p_run_model *model, char *buf, size_t cap);
/* Copies raw PRK author metadata bytes into buf (up to cap bytes, NO NUL terminator)
   and returns the total byte length (7 for "314rock", or 0 if absent / NULL). */
size_t p_run_model_author(const p_run_model *model, uint8_t *buf, size_t cap);

/* A session retains its own reference to the model weights. Calls on one session
   must be serialized. When supplied, options->threads must match the session. */
p_run_session *p_run_session_new(const p_run_model *model, uint32_t threads);
enum {
    P_RUN_BACKEND_FLOAT = 0,
    P_RUN_BACKEND_INTEGER_EXPERIMENTAL = 1,
    P_RUN_BACKEND_INTEGER_SYMMETRIC_EXPERIMENTAL = 2
};
/* Select an explicit backend. Returns NULL when the requested SIMD is unavailable. */
p_run_session *p_run_session_new_with_backend(const p_run_model *model,
                                              uint32_t threads, uint32_t backend);
/* Borrowed PCM. Valid until the next synthesis call on the session or session
   destruction. Copy it before making another call if it must outlive the view. */
int32_t p_run_session_synthesize_pcm(p_run_session *session, const char *text,
                                     const char *language, const char *voice,
                                     const p_run_options *options, p_run_pcm_view *out);

/* Pull-based streaming synthesis over sentence-aware chunks with continuous RNG state.
   Pass text != NULL for complete text, or text == NULL for an incremental stream
   fed via p_run_stream_push() and closed via p_run_stream_finish().
   The session must remain alive and idle until p_run_stream_free() is called. */
p_run_stream *p_run_stream_new(p_run_session *session, const char *text,
                               const char *language, const char *voice,
                               const p_run_options *options);
int32_t p_run_stream_push(p_run_stream *stream, const char *text);
void p_run_stream_finish(p_run_stream *stream);
void p_run_stream_cancel(p_run_stream *stream);
/* Synthesize the next chunk into *out (borrowed until the next call or stream free).
   Returns 0 when a chunk is produced, 1 when no chunk is currently available (done or
   awaiting push), 2 on invalid input or synthesis error, 3 on internal failure. */
int32_t p_run_stream_next(p_run_stream *stream, p_run_stream_chunk *out);
void p_run_stream_free(p_run_stream *stream);

void p_run_session_free(p_run_session *session);

#ifdef __cplusplus
}
#endif

#endif
