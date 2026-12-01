// C interface between the Kineto logger (logger.cc) and the Rust session
// (lib.rs). Keep both sides in sync with this file.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Borrowed, not NUL-terminated. `ptr == NULL` means the field is absent.
typedef struct PadocStr {
  const char* ptr;
  size_t len;
} PadocStr;

// One Chrome trace record, described the way ChromeTraceLogger would write it.
typedef struct PadocEvent {
  uint8_t ph;
  uint8_t has_dur;
  uint8_t has_id;
  // When set, the id is the string in pid_str / tid_str instead of pid / tid.
  uint8_t pid_is_str;
  uint8_t tid_is_str;
  // Nanoseconds; ts is relative to the Chrome trace base time.
  int64_t ts_ns;
  int64_t dur_ns;
  int64_t pid;
  int64_t tid;
  int64_t id;
  PadocStr name;
  PadocStr cat;
  PadocStr pid_str;
  PadocStr tid_str;
  // Body of the JSON "args" object without the surrounding braces.
  PadocStr args;
  PadocStr bp;
  PadocStr s;
} PadocEvent;

typedef struct PadocSession PadocSession;

PadocSession* padoc_kineto_session_new(PadocStr path);
void padoc_kineto_session_free(PadocSession* session);
// Top-level trace metadata; `distributedInfo` selects the rank id.
void padoc_kineto_session_metadata(
    PadocSession* session,
    PadocStr key,
    PadocStr value);
void padoc_kineto_session_set_rank(PadocSession* session, PadocStr rank);
void padoc_kineto_session_push(PadocSession* session, const PadocEvent* event);
// Compress and write the artifact. Returns 0 on success; otherwise writes a
// NUL-terminated message into `error`.
int padoc_kineto_session_finish(
    PadocSession* session,
    char* error,
    size_t error_capacity);

// Implemented in logger.cc: registers the `padoc://` protocol with Kineto.
void padoc_kineto_register_logger(void);

// Implemented in op_counter.cc: counts framework operations process-wide
// while started. The count never resets; callers take differences.
void padoc_kineto_op_counter_start(void);
void padoc_kineto_op_counter_stop(void);
uint64_t padoc_kineto_op_counter_read(void);

#ifdef __cplusplus
}
#endif
