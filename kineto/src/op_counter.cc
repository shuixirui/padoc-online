// Live count of framework operations, used to estimate how many events the
// running profiler window has collected so far.
//
// Kineto does not expose the size of its buffers while it is recording. The
// operators and autograd nodes that produce most events all pass through
// ATen's RecordFunction hooks, so a global callback can count them cheaply.

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

#include <ATen/record_function.h>

#include "padoc_kineto.h"

namespace {

std::atomic<uint64_t> g_ops{0};
std::mutex g_mutex;
bool g_active = false;
at::CallbackHandle g_handle = 0;

std::unique_ptr<at::ObserverContext> onStart(const at::RecordFunction&) {
  g_ops.fetch_add(1, std::memory_order_relaxed);
  return nullptr;
}

} // namespace

extern "C" void padoc_kineto_op_counter_start(void) {
  std::lock_guard<std::mutex> guard(g_mutex);
  if (g_active) {
    return;
  }
  g_handle = at::addGlobalCallback(
      at::RecordFunctionCallback(onStart).scopes(
          {at::RecordScope::FUNCTION,
           at::RecordScope::BACKWARD_FUNCTION,
           at::RecordScope::USER_SCOPE}));
  g_active = true;
}

extern "C" void padoc_kineto_op_counter_stop(void) {
  std::lock_guard<std::mutex> guard(g_mutex);
  if (!g_active) {
    return;
  }
  at::removeCallback(g_handle);
  g_active = false;
}

extern "C" uint64_t padoc_kineto_op_counter_read(void) {
  return g_ops.load(std::memory_order_relaxed);
}
