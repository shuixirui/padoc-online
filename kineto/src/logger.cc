// Kineto ActivityLogger that feeds PADOC instead of writing Chrome trace JSON.
//
// Kineto replays a finished profile into this logger when the trace is saved
// to a `padoc://` URL. Each handler below describes exactly the records that
// Kineto's ChromeTraceLogger (libkineto/src/output_json.cpp) writes for the
// same callback, so the artifact matches what PADOC would produce from the
// exported JSON file. Keep the two in step when updating PyTorch.

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#include <libkineto.h>
#include <output_base.h>

#include "padoc_kineto.h"

// Constructor of Kineto's own Chrome trace logger. Its class definition is
// not part of the installed headers, so it is reached through the exported
// symbol; weak, so that a PyTorch build without it still loads the plugin.
extern "C" void
_ZN9libkineto17ChromeTraceLoggerC1ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE(
    void* self,
    const std::string& traceFileName) __attribute__((weak));
// ChromeTraceLogger::finalizeTrace(int64_t endTime). The virtual overload
// takes a unique_ptr to a type that is incomplete here and cannot be called.
extern "C" void _ZN9libkineto17ChromeTraceLogger13finalizeTraceEl(
    void* self,
    int64_t endTime) __attribute__((weak));

namespace {

using libkineto::ActivityType;
using libkineto::ITraceActivity;

// ChromeTraceLogger::kSyncStreamTidOffset.
constexpr int64_t kSyncStreamTidOffset = 1000000;
constexpr std::string_view kParamCommsCallName = "record_param_comms";

PadocStr str(std::string_view value) {
  return PadocStr{value.data(), value.size()};
}

constexpr PadocStr kAbsent{nullptr, 0};

// --- ChromeTraceLogger string and time helpers -----------------------------

void sanitizeStrForJSON(std::string& value) {
  std::replace(value.begin(), value.end(), '\\', '/');
  value.erase(std::remove(value.begin(), value.end(), '\n'), value.end());
}

void escapeQuotesForJSON(std::string& value) {
  for (size_t pos = value.find('"'); pos != std::string::npos;
       pos = value.find('"', pos + 2)) {
    value.insert(pos, 1, '\\');
  }
}

void sanitizeForNonReadableChars(std::string& value) {
  for (char c : value) {
    if (!std::isprint(c)) {
      value = "unknown";
      break;
    }
  }
}

std::string stripQuotes(std::string s) {
  if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
    s.pop_back();
    s.erase(0, 1);
  }
  return s;
}

bool isWhitespace(std::string_view s) {
  return std::all_of(
      s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
}

int64_t sanitizeTid(int64_t tid) {
  if (tid == INT64_MIN) {
    return 0;
  }
  return std::abs(tid);
}

// ChromeTraceBaseTime: timestamps are relative to the start of the current
// three-month interval.
int64_t chromeBaseTime() {
  using trimonths = std::chrono::duration<int64_t, std::ratio<7889238>>;
  static const int64_t base =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::floor<trimonths>(std::chrono::system_clock::now())
              .time_since_epoch())
          .count();
  return base;
}

int64_t transToRelativeTime(int64_t time) {
  int64_t res = time - chromeBaseTime();
  return res < 0 ? 0 : res;
}

std::string formatDouble(double value) {
  char buffer[64];
  auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  return std::string(buffer, result.ptr);
}

// Builds the body of a JSON "args" object, as ChromeTraceLogger's ArgsBuilder.
class ArgsBuilder {
 public:
  void addRaw(std::string_view key, std::string_view value) {
    appendComma();
    buf_.append("\"").append(key).append("\": ").append(value);
  }

  void addQuoted(std::string_view key, std::string_view value) {
    appendComma();
    buf_.append("\"").append(key).append("\": \"").append(value).append("\"");
  }

  void appendFragment(std::string_view fragment) {
    if (fragment.empty() || isWhitespace(fragment)) {
      return;
    }
    appendComma();
    buf_.append(fragment);
  }

  [[nodiscard]] PadocStr field() const {
    return buf_.empty() ? kAbsent : str(buf_);
  }

 private:
  void appendComma() {
    if (!buf_.empty()) {
      buf_.append(",");
    }
  }
  std::string buf_;
};

// Build Kineto's ChromeTraceLogger for `path`. PyTorch lets a profile be saved
// only once, so writing the stock JSON next to the artifact (to compare the
// two) has to happen inside the same save.
std::unique_ptr<libkineto::ActivityLogger> makeChromeLogger(
    const std::string& path) {
  auto* construct =
      &_ZN9libkineto17ChromeTraceLoggerC1ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE;
  if (construct == nullptr ||
      &_ZN9libkineto17ChromeTraceLogger13finalizeTraceEl == nullptr) {
    throw std::runtime_error(
        "padoc: this PyTorch build does not export Kineto's Chrome trace logger");
  }
  // Far larger than the real object, whose size is not visible here. The
  // logger's own virtual destructor releases the block.
  constexpr size_t kStorage = 1 << 16;
  void* storage = ::operator new(kStorage);
  try {
    construct(storage, path);
  } catch (...) {
    ::operator delete(storage);
    throw;
  }
  return std::unique_ptr<libkineto::ActivityLogger>(
      static_cast<libkineto::ActivityLogger*>(storage));
}

// A process or thread id: Chrome traces use both numbers and labels.
struct Id {
  // A template so that a literal 0 is a number, not a null label.
  template <std::integral T>
  Id(T value) : number(static_cast<int64_t>(value)), isLabel(false) {}
  Id(const std::string& value) : label(value), isLabel(true) {}
  Id(const char* value) : label(value), isLabel(true) {}

  int64_t number{0};
  std::string label;
  bool isLabel;
};

class PadocLogger : public libkineto::ActivityLogger {
 public:
  explicit PadocLogger(const std::string& path)
      : session_(padoc_kineto_session_new(str(path))) {
    if (session_ == nullptr) {
      throw std::runtime_error("padoc: could not start a session");
    }
    const char* chromeTrace = std::getenv("PADOC_KINETO_CHROME_TRACE");
    if (chromeTrace != nullptr && chromeTrace[0] != '\0') {
      try {
        chrome_ = makeChromeLogger(chromeTrace);
      } catch (...) {
        padoc_kineto_session_free(session_);
        throw;
      }
    }
  }

  ~PadocLogger() override {
    padoc_kineto_session_free(session_);
  }

  PadocLogger(const PadocLogger&) = delete;
  PadocLogger& operator=(const PadocLogger&) = delete;

  void handleTraceStart(
      const std::unordered_map<std::string, std::string>& metadata,
      const std::string& deviceProperties) override {
    if (chrome_) {
      chrome_->handleTraceStart(metadata, deviceProperties);
    }
    for (const auto& [key, value] : metadata) {
      if (key == "distributedInfo") {
        distInfoPresent_ = true;
      }
      std::string sanitized = value;
      sanitizeStrForJSON(sanitized);
      padoc_kineto_session_metadata(session_, str(key), str(sanitized));
    }
  }

  void handleDeviceInfo(
      const libkineto::DeviceInfo& info,
      int64_t time) override {
    if (chrome_) {
      chrome_->handleDeviceInfo(info, time);
    }
    std::string name = info.name;
    sanitizeStrForJSON(name);
    escapeQuotesForJSON(name);

    std::string label = info.label;
    sanitizeStrForJSON(label);
    escapeQuotesForJSON(label);

    time = transToRelativeTime(time);
    metadataEvent("process_name", time, info.id, 0, "name", quoted(name));
    metadataEvent("process_labels", time, info.id, 0, "labels", quoted(label));
    metadataEvent(
        "process_sort_index",
        time,
        info.id,
        0,
        "sort_index",
        std::to_string(info.sortIndex));
  }

  void handleResourceInfo(
      const libkineto::ResourceInfo& info,
      int64_t time) override {
    if (chrome_) {
      chrome_->handleResourceInfo(info, time);
    }
    std::string name = info.name;
    if (info.resourceType == libkineto::ResourceType::HOST_THREAD) {
      name = "thread " + std::to_string(info.id) + " (" + info.name + ")";
    }
    sanitizeStrForJSON(name);
    escapeQuotesForJSON(name);

    time = transToRelativeTime(time);
    int64_t tid = sanitizeTid(info.id);
    metadataEvent(
        "thread_name", time, info.deviceId, tid, "name", quoted(name));
    metadataEvent(
        "thread_sort_index",
        time,
        info.deviceId,
        tid,
        "sort_index",
        std::to_string(info.sortIndex));
  }

  void handleOverheadInfo(const OverheadInfo& info, int64_t time) override {
    if (chrome_) {
      chrome_->handleOverheadInfo(info, time);
    }
    std::string name = info.name;
    sanitizeStrForJSON(name);
    escapeQuotesForJSON(name);

    time = transToRelativeTime(time);
    metadataEvent("process_name", time, -1, 0, "name", quoted(name));
    metadataEvent(
        "process_sort_index",
        time,
        -1,
        0,
        "sort_index",
        std::to_string(0x100000All));
  }

  void handleTraceSpan(const libkineto::TraceSpan& span) override {
    if (chrome_) {
      chrome_->handleTraceSpan(span);
    }
    int64_t start = transToRelativeTime(span.startTime);
    int64_t dur = (span.endTime == 0) ? 0 : span.endTime - span.startTime;

    ArgsBuilder args;
    args.addRaw("Op count", std::to_string(span.opCount));
    completeEvent(
        "Trace",
        span.prefix + span.name + " (" + std::to_string(span.iteration) + ")",
        "Spans",
        span.name,
        start,
        dur,
        args);
    metadataEvent(
        "process_sort_index",
        start,
        "Spans",
        0,
        "sort_index",
        std::to_string(0x20000000ll));

    ArgsBuilder none;
    instantEvent(
        "",
        "Iteration Start: " + span.name,
        "g",
        "Traces",
        "Trace " + span.name,
        start,
        none);
  }

  void handleActivity(const ITraceActivity& op) override {
    if (chrome_) {
      chrome_->handleActivity(op);
    }
    if (op.type() == ActivityType::CPU_INSTANT_EVENT) {
      ArgsBuilder args;
      args.appendFragment(op.metadataJson());
      instantEvent(
          toString(op.type()),
          op.name(),
          "t",
          op.deviceId(),
          sanitizeTid(op.resourceId()),
          transToRelativeTime(op.timestamp()),
          args);
      return;
    }

    switch (op.type()) {
      case ActivityType::HARDWARE_COUNTERS:
      case ActivityType::MTIA_COUNTERS:
      case ActivityType::XPU_SCOPE_PROFILER:
        handleCounterEvent(op);
        return;
      default:
        break;
    }

    int64_t ts = op.timestamp();
    int64_t duration = std::max<int64_t>(op.duration(), 0);

    if (op.type() == ActivityType::GPU_USER_ANNOTATION) {
      ts -= 1;
      duration += 2;
    }

    // ChromeTraceLogger narrows the id to int; keep the same value.
    int external_id = 0;
    if (op.linkedActivity()) {
      external_id = op.linkedActivity()->correlationId();
    } else {
      static const std::set<ActivityType> excludedTypes = {
          ActivityType::GPU_MEMCPY,
          ActivityType::GPU_MEMSET,
          ActivityType::CONCURRENT_KERNEL,
          ActivityType::CUDA_RUNTIME,
          ActivityType::CUDA_DRIVER,
          ActivityType::XPU_RUNTIME,
          ActivityType::XPU_DRIVER,
          ActivityType::PRIVATEUSE1_RUNTIME,
          ActivityType::PRIVATEUSE1_DRIVER};
      if (!excludedTypes.contains(op.type())) {
        external_id = op.correlationId();
      }
    }
    ArgsBuilder args;
    if (external_id != 0) {
      args.addRaw("External id", std::to_string(external_id));
    }
    std::string op_metadata = op.metadataJson();
    sanitizeStrForJSON(op_metadata);
    args.appendFragment(op_metadata);

    const auto* linkedOp = op.linkedActivity();
    if (linkedOp != nullptr && linkedOp->name() == kParamCommsCallName) {
      if (op.type() == ActivityType::CONCURRENT_KERNEL) {
        appendCollectiveMetadata(args, *linkedOp);
      } else if (
          op.type() == ActivityType::MTIA_CCP_EVENTS &&
          op.name().starts_with("hccl::")) {
        appendCollectiveMetadata(args, *linkedOp);
      }
    }

    int64_t device = op.deviceId();
    int64_t resource = op.resourceId();

    const bool streamSync =
        op.type() == ActivityType::CUDA_SYNC && op.name() == "Stream Sync";
    if (streamSync) {
      int64_t syncTid = resource + kSyncStreamTidOffset;
      int64_t key = (device << 32) | syncTid;
      if (syncStreamMetadataEmitted_.insert(key).second) {
        int64_t metaTime = transToRelativeTime(ts);
        metadataEvent(
            "thread_name",
            metaTime,
            device,
            syncTid,
            "name",
            quoted("stream " + std::to_string(resource) + " (sync)"));
        metadataEvent(
            "thread_sort_index",
            metaTime,
            device,
            syncTid,
            "sort_index",
            std::to_string(resource));
      }
      resource = syncTid;
    }

    std::string op_name = op.name() == "kernel" ? "Kernel" : op.name();
    sanitizeStrForJSON(op_name);
    sanitizeForNonReadableChars(op_name);

    // ChromeTraceLogger writes these flows as extra fields on the slice
    // (bind_id, flow_in/flow_out), which PADOC's event model does not carry.
    const bool inlineInstructionFlow = op.flowId() > 0 &&
        op.type() == ActivityType::MTIA_INSIGHT &&
        op.getMetadataValue("event_type") == "instruction_trace";

    completeEvent(
        toString(op.type()),
        op_name,
        device,
        sanitizeTid(resource),
        transToRelativeTime(ts),
        duration,
        args);
    if (op.flowId() > 0 && !inlineInstructionFlow) {
      handleGenericLink(op, streamSync);
    }
  }

  void handleGenericActivity(
      const libkineto::GenericTraceActivity& activity) override {
    handleActivity(activity);
  }

  void finalizeMemoryTrace(const std::string&, const libkineto::Config&)
      override {}

  void finalizeTrace(
      const libkineto::Config& /*config*/,
      std::unique_ptr<libkineto::ActivityBuffers> /*buffers*/,
      int64_t endTime) override {
    if (chrome_) {
      _ZN9libkineto17ChromeTraceLogger13finalizeTraceEl(chrome_.get(), endTime);
    }
    ArgsBuilder none;
    instantEvent(
        "", "Record Window End", "g", "", "", transToRelativeTime(endTime), none);

    // ChromeTraceLogger::addOnDemandDistMetadata.
    if (!distInfoPresent_ && !distBackend_.empty()) {
      padoc_kineto_session_set_rank(session_, str(distRank_));
    }

    char error[1024] = {0};
    if (padoc_kineto_session_finish(session_, error, sizeof(error)) != 0) {
      throw std::runtime_error(std::string("padoc: ") + error);
    }
  }

 private:
  static std::string quoted(const std::string& value) {
    return "\"" + value + "\"";
  }

  static void setIds(PadocEvent& event, const Id& pid, const Id& tid) {
    if (pid.isLabel) {
      event.pid_is_str = 1;
      event.pid_str = str(pid.label);
    } else {
      event.pid = pid.number;
    }
    if (tid.isLabel) {
      event.tid_is_str = 1;
      event.tid_str = str(tid.label);
    } else {
      event.tid = tid.number;
    }
  }

  void metadataEvent(
      std::string_view name,
      int64_t ts,
      const Id& pid,
      const Id& tid,
      std::string_view argKey,
      std::string_view argValue) {
    ArgsBuilder args;
    args.addRaw(argKey, argValue);
    PadocEvent event{};
    event.ph = 'M';
    event.ts_ns = ts;
    event.name = str(name);
    event.args = args.field();
    setIds(event, pid, tid);
    padoc_kineto_session_push(session_, &event);
  }

  void completeEvent(
      std::string_view cat,
      std::string_view name,
      const Id& pid,
      const Id& tid,
      int64_t ts,
      int64_t dur,
      const ArgsBuilder& args) {
    PadocEvent event{};
    event.ph = 'X';
    event.ts_ns = ts;
    event.has_dur = 1;
    event.dur_ns = dur;
    event.name = str(name);
    event.cat = str(cat);
    event.args = args.field();
    setIds(event, pid, tid);
    padoc_kineto_session_push(session_, &event);
  }

  void instantEvent(
      std::string_view cat,
      std::string_view name,
      std::string_view scope,
      const Id& pid,
      const Id& tid,
      int64_t ts,
      const ArgsBuilder& args) {
    PadocEvent event{};
    event.ph = 'i';
    event.ts_ns = ts;
    event.name = str(name);
    event.cat = cat.empty() ? kAbsent : str(cat);
    event.s = str(scope);
    event.args = args.field();
    setIds(event, pid, tid);
    padoc_kineto_session_push(session_, &event);
  }

  void counterEvent(
      std::string_view cat,
      std::string_view name,
      const Id& pid,
      const Id& tid,
      int64_t ts,
      const ArgsBuilder& args) {
    PadocEvent event{};
    event.ph = 'C';
    event.ts_ns = ts;
    event.name = str(name);
    event.cat = str(cat);
    event.args = args.field();
    setIds(event, pid, tid);
    padoc_kineto_session_push(session_, &event);
  }

  void flowEvent(
      char type,
      int64_t id,
      int64_t pid,
      int64_t tid,
      int64_t ts,
      std::string_view name) {
    PadocEvent event{};
    event.ph = static_cast<uint8_t>(type);
    event.ts_ns = ts;
    event.has_id = 1;
    event.id = id;
    event.name = str(name);
    event.cat = str(name);
    event.bp = type == 'f' ? str("e") : kAbsent;
    setIds(event, pid, tid);
    padoc_kineto_session_push(session_, &event);
  }

  void handleCounterEvent(const ITraceActivity& op) {
    int64_t ts = transToRelativeTime(op.timestamp());
    if (op.type() == ActivityType::HARDWARE_COUNTERS) {
      const std::string pid =
          "GPU " + std::to_string(op.deviceId()) + " Counters";
      const std::string tid = std::to_string(sanitizeTid(op.resourceId()));
      for (const auto& [name, value] : op.counterValues()) {
        ArgsBuilder args;
        args.addRaw("", formatDouble(value));
        counterEvent(toString(op.type()), name, pid, tid, ts, args);
      }
      return;
    }

    ArgsBuilder args;
    for (const auto& [name, value] : op.counterValues()) {
      args.addRaw(name, formatDouble(value));
    }
    counterEvent(
        toString(op.type()),
        op.name(),
        op.deviceId(),
        sanitizeTid(op.resourceId()),
        ts,
        args);
  }

  void handleGenericLink(const ITraceActivity& act, bool streamSync) {
    const char* name = nullptr;
    if (act.flowType() == static_cast<int>(libkineto::kLinkFwdBwd)) {
      name = "fwdbwd";
    } else if (act.flowType() == static_cast<int>(libkineto::kLinkAsyncCpuGpu)) {
      name = "ac2g";
    } else {
      return;
    }
    int64_t tid = act.resourceId();
    if (streamSync) {
      tid += kSyncStreamTidOffset;
    }
    flowEvent(
        act.flowStart() ? 's' : 'f',
        act.flowId(),
        act.deviceId(),
        sanitizeTid(tid),
        transToRelativeTime(act.timestamp()),
        name);
  }

  static void appendCollectiveArgs(
      ArgsBuilder& args,
      const ITraceActivity& record) {
    auto collectiveName =
        stripQuotes(record.getMetadataValue("Collective name"));
    const auto inMsgSize = record.getMetadataValue("In msg nelems");
    const auto outMsgSize = record.getMetadataValue("Out msg nelems");
    const auto groupSize = record.getMetadataValue("Group size");
    auto dtype = stripQuotes(record.getMetadataValue("dtype"));
    if (!collectiveName.empty() && !inMsgSize.empty() && !outMsgSize.empty() &&
        !groupSize.empty() && !dtype.empty()) {
      args.addQuoted("Collective name", collectiveName);
      args.addRaw("In msg nelems", inMsgSize);
      args.addRaw("Out msg nelems", outMsgSize);
      args.addRaw("Group size", groupSize);
      args.addQuoted("dtype", dtype);
    }

    for (const char* key : {"Input Tensors start", "Output Tensors start"}) {
      auto value = stripQuotes(record.getMetadataValue(key));
      if (!value.empty()) {
        args.addQuoted(key, value);
      }
    }

    auto inSplitSize = stripQuotes(record.getMetadataValue("In split size"));
    auto outSplitSize = stripQuotes(record.getMetadataValue("Out split size"));
    if (!inSplitSize.empty() && !outSplitSize.empty()) {
      args.addQuoted("In split size", inSplitSize);
      args.addQuoted("Out split size", outSplitSize);
    }

    for (const char* key :
         {"Process Group Name",
          "Process Group Description",
          "Process Group Ranks"}) {
      auto value = stripQuotes(record.getMetadataValue(key));
      if (!value.empty()) {
        args.addQuoted(key, value);
      }
    }

    for (const char* key : {"Dst Rank", "Src Rank", "Seq", "Comms Id"}) {
      const auto value = record.getMetadataValue(key);
      if (!value.empty()) {
        args.addRaw(key, value);
      }
    }
  }

  void appendCollectiveMetadata(
      ArgsBuilder& args,
      const ITraceActivity& record) {
    appendCollectiveArgs(args, record);

    auto processGroupDesc =
        stripQuotes(record.getMetadataValue("Process Group Description"));
    if (distBackend_.empty() && processGroupDesc == "default_pg") {
      distBackend_ = "set";
      distRank_ = record.getMetadataValue("Rank");
    }
  }

  PadocSession* session_;
  // Optional stock logger that receives the same callbacks.
  std::unique_ptr<libkineto::ActivityLogger> chrome_;
  std::set<int64_t> syncStreamMetadataEmitted_;
  bool distInfoPresent_{false};
  std::string distBackend_;
  std::string distRank_;
};

} // namespace

extern "C" void padoc_kineto_register_logger(void) {
  libkineto::registerLoggerFactory("padoc", [](const std::string& path) {
    return std::make_unique<PadocLogger>(path);
  });
}
