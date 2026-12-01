//! Incremental compression for producers that hand PADOC events directly.
//!
//! File ingest decodes a whole Chrome trace into a [`Trace`](crate::Trace)
//! before compression. A profiler that already holds its events in memory can
//! instead push them one at a time: each event is interned into its template
//! immediately and only the flat stream references are kept, so no decoded
//! event list is retained.
//!
//! The result is the same [`CompressedTrace`] that
//! [`TemplateCompressor::compress`] produces for the equivalent Chrome trace
//! file: both paths share one normalization step and the same timestamp
//! origin rule.

use std::collections::BTreeMap;

use ahash::AHashMap;

use crate::compressor::TemplateCompressor;
use crate::event::Template;
use crate::node::{CpuBatchNode, GpuNode, InstanceId, Node, TemplateId};
use crate::trace::{CompressedTrace, MetadataEvent};
use crate::trace_stream::{normalize_raw_event, Normalized, RawEvent};
use crate::Result;

/// One Chrome trace record, with the field meanings of the Chrome trace
/// event format. `ts` and `dur` are integer microseconds and `ts` is absolute.
#[derive(Clone, Debug, Default)]
pub struct OnlineEvent {
    /// Phase byte such as `b'X'`; metadata records use `b'M'`.
    pub ph: u8,
    pub name: String,
    pub cat: Option<String>,
    pub ts: i64,
    pub dur: Option<i64>,
    pub pid: i64,
    pub tid: String,
    pub args: Option<serde_json::Map<String, serde_json::Value>>,
    pub id: Option<i64>,
    pub bp: Option<String>,
    pub s: Option<String>,
}

#[derive(Default)]
struct StreamRefs {
    templates: Vec<TemplateId>,
    instances: Vec<InstanceId>,
}

/// Builds one single-rank artifact from pushed events.
pub struct OnlineCompressor {
    compressor: TemplateCompressor,
    rank: String,
    streams: AHashMap<i64, AHashMap<String, AHashMap<u8, StreamRefs>>>,
    metadata: Vec<MetadataEvent>,
    min_ts: i64,
    events: usize,
}

impl OnlineCompressor {
    /// Start an artifact for the rank id `rank`.
    pub fn new(rank: impl Into<String>) -> Self {
        Self {
            compressor: TemplateCompressor::new(),
            rank: rank.into(),
            streams: AHashMap::new(),
            metadata: Vec::new(),
            min_ts: i64::MAX,
            events: 0,
        }
    }

    /// Replace the rank id, for producers that learn it after the first event.
    pub fn set_rank(&mut self, rank: impl Into<String>) {
        self.rank = rank.into();
    }

    /// Number of stream events pushed so far, excluding metadata records.
    pub fn event_count(&self) -> usize {
        self.events
    }

    /// Add one record. Metadata records are kept in arrival order; every
    /// other record joins its `(pid, tid, phase)` stream.
    pub fn push(&mut self, event: OnlineEvent) {
        let raw = RawEvent {
            name: Some(event.name),
            ph: Some((event.ph as char).to_string()),
            ts: Some(event.ts),
            dur: event.dur,
            cat: event.cat,
            pid: Some(event.pid),
            tid: Some(event.tid),
            args: event.args,
            id: event.id,
            bp: event.bp,
            s: event.s,
        };
        let event = match normalize_raw_event(raw) {
            Normalized::Metadata(metadata) => {
                self.metadata.push(metadata);
                return;
            }
            Normalized::Event(event) => event,
        };

        if event.ts < self.min_ts {
            self.min_ts = event.ts;
        }
        self.events += 1;

        // Same GPU-stream rule as the file encoder.
        let (template, instance) = if event.tid.contains("stream") {
            self.compressor.intern_kernel_template(&event, &event.tid)
        } else {
            self.compressor.intern_event_template(&event)
        };

        let threads = self.streams.entry(event.pid).or_default();
        let phases = match threads.get_mut(event.tid.as_str()) {
            Some(phases) => phases,
            None => threads.entry(event.tid).or_default(),
        };
        let refs = phases.entry(event.ph.0).or_default();
        refs.templates.push(template);
        refs.instances.push(instance);
    }

    /// Finish the artifact: shift timestamps to the trace origin and compact
    /// every template column.
    pub fn finish(mut self) -> Result<CompressedTrace> {
        let start_ts = if self.min_ts == i64::MAX {
            0
        } else {
            self.min_ts
        };
        for template in &mut self.compressor.templates {
            match template {
                Template::Cpu(t) => t.ts.subtract_offset(start_ts),
                Template::Gpu(t) => t.ts.subtract_offset(start_ts),
            }
        }
        self.compressor.finalize_templates();

        let mut rank_streams = BTreeMap::new();
        for (pid, threads) in self.streams {
            let mut out_threads = BTreeMap::new();
            for (tid, phases) in threads {
                let gpu = tid.contains("stream");
                let mut out_phases = BTreeMap::new();
                for (phase, refs) in phases {
                    let node = if gpu {
                        Node::Gpu(GpuNode {
                            templates: refs.templates,
                            instances: refs.instances,
                        })
                    } else {
                        Node::CpuBatch(CpuBatchNode {
                            templates: refs.templates,
                            instances: refs.instances,
                        })
                    };
                    out_phases.insert(phase, node);
                }
                out_threads.insert(tid, out_phases);
            }
            rank_streams.insert(pid, out_threads);
        }

        let mut compressed = CompressedTrace {
            templates: std::mem::take(&mut self.compressor.templates),
            ..CompressedTrace::default()
        };
        compressed.ranks.insert(self.rank.clone(), rank_streams);
        compressed
            .start_timestamp
            .insert(self.rank.clone(), start_ts);
        compressed.metadata.insert(self.rank, self.metadata);
        Ok(compressed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::compare_traces;
    use crate::{decompress, Trace};

    fn args(json: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
        Some(serde_json::from_str(json).unwrap())
    }

    fn sample_events() -> Vec<OnlineEvent> {
        let mut events = vec![OnlineEvent {
            ph: b'M',
            name: "process_name".into(),
            ts: 900,
            pid: 7,
            tid: "0".into(),
            args: args(r#"{"name": "python"}"#),
            ..OnlineEvent::default()
        }];
        for i in 0..50i64 {
            events.push(OnlineEvent {
                ph: b'X',
                name: format!("aten::op{}", i % 3),
                cat: Some("cpu_op".into()),
                ts: 1_000 + i * 10,
                dur: Some(5 + i % 4),
                pid: 7,
                tid: "7".into(),
                args: args(&format!(r#"{{"External id": {i}, "Ev Idx": {i}.5}}"#)),
                ..OnlineEvent::default()
            });
            events.push(OnlineEvent {
                ph: b'X',
                name: "kernel".into(),
                cat: Some("kernel".into()),
                ts: 1_003 + i * 10,
                dur: Some(2),
                pid: 0,
                tid: "7".into(),
                args: args(&format!(r#"{{"stream": 7, "correlation": {i}}}"#)),
                ..OnlineEvent::default()
            });
            events.push(OnlineEvent {
                ph: b's',
                name: "ac2g".into(),
                cat: Some("ac2g".into()),
                ts: 1_001 + i * 10,
                pid: 7,
                tid: "7".into(),
                id: Some(i),
                ..OnlineEvent::default()
            });
        }
        events
    }

    fn chrome_json(events: &[OnlineEvent]) -> String {
        let records: Vec<serde_json::Value> = events
            .iter()
            .map(|e| {
                let mut object = serde_json::Map::new();
                object.insert("ph".into(), (e.ph as char).to_string().into());
                object.insert("name".into(), e.name.clone().into());
                object.insert("ts".into(), e.ts.into());
                object.insert("pid".into(), e.pid.into());
                object.insert("tid".into(), e.tid.parse::<i64>().unwrap().into());
                if let Some(cat) = &e.cat {
                    object.insert("cat".into(), cat.clone().into());
                }
                if let Some(dur) = e.dur {
                    object.insert("dur".into(), dur.into());
                }
                if let Some(id) = e.id {
                    object.insert("id".into(), id.into());
                }
                if let Some(args) = &e.args {
                    object.insert("args".into(), args.clone().into());
                }
                object.into()
            })
            .collect();
        serde_json::json!({ "traceEvents": records }).to_string()
    }

    #[test]
    fn pushed_events_match_file_ingest_of_the_same_trace() {
        let events = sample_events();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run.json");
        std::fs::write(&path, chrome_json(&events)).unwrap();
        let from_file = Trace::from_file(&path).unwrap();

        let mut online = OnlineCompressor::new("run");
        for event in events {
            online.push(event);
        }
        assert_eq!(online.event_count(), 150);
        let compressed = online.finish().unwrap();
        let from_online = decompress(&compressed);

        assert_eq!(from_online.start_timestamp["run"], 1_000);
        let report = compare_traces(&from_file, &from_online);
        assert!(report.is_ok(), "{report:?}");
        assert_eq!(report.matching_events, 150);
    }

    #[test]
    fn online_artifact_survives_serialization() {
        let mut online = OnlineCompressor::new("run");
        for event in sample_events() {
            online.push(event);
        }
        let compressed = online.finish().unwrap();
        let direct = decompress(&compressed);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run.padoc");
        compressed.write_to_path(&path, 3).unwrap();
        let reread = decompress(&CompressedTrace::read_from_path(&path).unwrap());

        let report = compare_traces(&direct, &reread);
        assert!(report.is_ok(), "{report:?}");
    }

    #[test]
    fn empty_session_yields_an_empty_rank() {
        let compressed = OnlineCompressor::new("run").finish().unwrap();
        assert!(compressed.templates.is_empty());
        assert_eq!(compressed.start_timestamp["run"], 0);
        assert_eq!(decompress(&compressed).event_count(), 0);
    }
}
