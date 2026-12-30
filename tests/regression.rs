//! Regression tests for the defects fixed in v0.1.1 (DECISIONS #70–#75).
//!
//! Each one fails on v0.1.0. Where a race is involved, the test also asserts
//! that the race window actually occurred (METHODOLOGY §7).

use gvector::dataset::random_vectors;
use gvector::distance::Metric;
use gvector::index::hnsw::HnswParams;
use gvector::index::segmented::SegmentedIndex;
use gvector::index::IndexError;
use gvector::meta::{Filter, MetaValue, Metadata, Predicate};
use gvector::storage::temp_dir;
use gvector::storage::wal::SyncPolicy;
use gvector::types::VectorId;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

fn quick_params() -> HnswParams {
    HnswParams {
        ef_construction: 40,
        ..Default::default()
    }
}

fn group(v: i64) -> Metadata {
    [("g".to_string(), MetaValue::Int(v))].into()
}

fn group_is(v: i64) -> Filter {
    Filter {
        must: vec![Predicate::Eq {
            key: "g".into(),
            value: MetaValue::Int(v),
        }],
    }
}

fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// #70: deleting the neighbourhood of the query must reveal the next-nearest
/// live records, not an empty result.
#[test]
fn deleting_the_nearest_records_does_not_empty_the_result() {
    let vecs = random_vectors(5_000, 16, 1);
    let q = &vecs[0];
    let mut by_distance: Vec<usize> = (0..vecs.len()).collect();
    by_distance.sort_by(|&a, &b| l2(&vecs[a], q).total_cmp(&l2(&vecs[b], q)));

    for deleted in [10usize, 20, 50, 200, 1_000] {
        let idx = SegmentedIndex::new(16, Metric::L2, HnswParams::default(), 5_000);
        for (i, v) in vecs.iter().enumerate() {
            idx.insert_shared(VectorId(i as u64), v).unwrap();
        }
        idx.wait_for_background();
        for &i in &by_distance[..deleted] {
            idx.delete_shared(VectorId(i as u64)).unwrap();
        }
        let expected = &by_distance[deleted..deleted + 10];
        let got = idx.search_shared(q, 10);
        assert_eq!(got.len(), 10, "{deleted} deletions left a short result");
        let hits = got
            .iter()
            .filter(|r| expected.contains(&(r.id.0 as usize)))
            .count();
        assert!(hits >= 9, "recall {hits}/10 after {deleted} deletions");
    }
}

/// #71: searches (filtered, i.e. the scan arm), `len_shared`, the writer and the
/// background workers must not deadlock on each other.
#[test]
fn filtered_search_len_and_writer_do_not_deadlock() {
    const WRITES: u64 = 4_000;
    let vecs = Arc::new(random_vectors(WRITES as usize, 4, 3));
    let mut idx = SegmentedIndex::new(
        4,
        Metric::L2,
        HnswParams {
            m: 4,
            m_max0: 8,
            ef_construction: 10,
            ..Default::default()
        },
        20,
    );
    idx.set_max_segments(6);
    let idx = Arc::new(idx);
    let stop = Arc::new(AtomicBool::new(false));

    // Detached threads: on a deadlock they can never be joined, so the test
    // reports through a channel with a timeout instead of hanging CI.
    for t in 0..8usize {
        let (idx, vecs, stop) = (idx.clone(), vecs.clone(), stop.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if t % 2 == 0 {
                    idx.len_shared();
                } else {
                    idx.search_filtered(&vecs[t], 5, &group_is(t as i64));
                }
            }
        });
    }
    let (tx, rx) = mpsc::channel();
    {
        let (idx, vecs) = (idx.clone(), vecs.clone());
        std::thread::spawn(move || {
            for i in 0..WRITES {
                idx.insert_with_meta(VectorId(i), &vecs[i as usize], group((i % 40) as i64))
                    .unwrap();
            }
            idx.wait_for_background();
            tx.send(()).unwrap();
        });
    }
    let finished = rx.recv_timeout(Duration::from_secs(90));
    stop.store(true, Ordering::Relaxed);
    assert!(finished.is_ok(), "DEADLOCK: the writer made no progress");
    assert_eq!(idx.len_shared() as u64, WRITES);
}

/// #71: a record acknowledged before a search starts must be visible to it, no
/// matter how many sealings and merges happen meanwhile. `k` exceeds the record
/// count, so the search must return everything.
#[test]
fn acknowledged_records_never_vanish_while_sealing() {
    let vecs = random_vectors(3_000, 4, 2);
    let idx = SegmentedIndex::new(4, Metric::L2, quick_params(), 40);
    let acked = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let (searches, incomplete, during_seal) =
        (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    std::thread::scope(|s| {
        for _ in 0..3 {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let before = acked.load(Ordering::Acquire) as usize;
                    if idx.sealing_count() > 0 {
                        during_seal.fetch_add(1, Ordering::Relaxed);
                    }
                    let got = idx.search_shared(&[0.0; 4], 100_000).len();
                    let len = idx.len_shared();
                    searches.fetch_add(1, Ordering::Relaxed);
                    if got < before || len < before {
                        incomplete.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
        for (i, v) in vecs.iter().enumerate() {
            idx.insert_shared(VectorId(i as u64), v).unwrap();
            acked.store(i as u64 + 1, Ordering::Release);
        }
        stop.store(true, Ordering::Relaxed);
    });
    assert!(
        during_seal.load(Ordering::Relaxed) > 0,
        "no search overlapped a sealing — the race was not exercised"
    );
    assert_eq!(
        incomplete.load(Ordering::Relaxed),
        0,
        "of {} searches, some missed acknowledged records",
        searches.load(Ordering::Relaxed)
    );
}

/// #72: a record updated (delete + re-insert) while a merge is copying its old
/// version must stay filterable and deletable afterwards. The merged segment
/// lands AFTER the segment holding the live copy, carrying the old tombstone.
#[test]
fn records_updated_during_a_merge_stay_reachable() {
    let vecs = random_vectors(16_000, 16, 5);
    let mut idx = SegmentedIndex::new(16, Metric::L2, HnswParams::default(), 3_000);
    idx.set_max_segments(3);
    for i in 0..12_000u64 {
        idx.insert_with_meta(VectorId(i), &vecs[i as usize], group((i < 50) as i64))
            .unwrap();
    }
    idx.wait_for_seal();
    assert!(idx.merge_in_flight(), "the merge window was not caught");
    // The updated records go into a segment big enough not to be the next victim.
    idx.set_seal_threshold(3_500);
    for i in 0..50u64 {
        idx.delete_shared(VectorId(i)).unwrap();
        idx.insert_with_meta(VectorId(i), &vecs[i as usize], group(1))
            .unwrap();
    }
    for i in 12_000..15_450u64 {
        idx.insert_with_meta(VectorId(i), &vecs[i as usize], group(0))
            .unwrap();
    }
    idx.wait_for_seal();
    assert_eq!(
        idx.merge_count(),
        0,
        "the merge finished before the re-inserted records were sealed — the race was not exercised"
    );
    idx.wait_for_background();

    let filtered = idx.search_filtered(&vecs[0], 50, &group_is(1));
    assert_eq!(filtered.len(), 50, "updated records vanished from filters");
    for i in 0..50u64 {
        idx.delete_shared(VectorId(i))
            .unwrap_or_else(|e| panic!("live record {i} cannot be deleted: {e}"));
        assert_eq!(
            idx.delete_shared(VectorId(i)),
            Err(IndexError::NotFound(VectorId(i)))
        );
    }
    assert_eq!(idx.len_shared(), 15_400);
}

/// #73: when a checkpoint fails, writes acknowledged afterwards must survive a
/// restart.
#[test]
fn writes_after_a_failed_checkpoint_survive_restart() {
    let dir = temp_dir("failed-checkpoint");
    let vecs = random_vectors(40, 8, 4);
    let open = || {
        SegmentedIndex::open_durable(
            dir.clone(),
            8,
            Metric::L2,
            quick_params(),
            1_000,
            SyncPolicy::PerOp,
        )
        .unwrap()
    };
    let insert = |idx: &SegmentedIndex, range: std::ops::Range<u64>| {
        for i in range {
            idx.insert_shared(VectorId(i), &vecs[i as usize]).unwrap();
        }
    };
    // Occupying the temp name with a directory makes the manifest write fail.
    let blocker = dir.join("MANIFEST.tmp");

    let idx = open();
    insert(&idx, 0..10);
    std::fs::create_dir(&blocker).unwrap();
    assert!(idx.checkpoint().is_err(), "the failure was not simulated");
    std::fs::remove_dir(&blocker).unwrap();
    insert(&idx, 10..30);
    idx.delete_shared(VectorId(0)).unwrap();
    drop(idx);

    let idx = open();
    assert_eq!(idx.len_shared(), 29, "acknowledged writes were lost");
    // The retry reuses the failed attempt's generation, hence its file names.
    idx.checkpoint().unwrap();
    insert(&idx, 30..40);
    drop(idx);
    assert_eq!(open().len_shared(), 39);
}

/// #75: `k` comes from outside; it must not size an allocation or overflow.
#[test]
fn absurd_k_returns_everything_instead_of_aborting() {
    let vecs = random_vectors(300, 8, 6);
    let idx = SegmentedIndex::new(8, Metric::L2, quick_params(), 200);
    for (i, v) in vecs.iter().enumerate() {
        idx.insert_with_meta(VectorId(i as u64), v, group((i % 2) as i64))
            .unwrap();
    }
    for k in [1_000_000_000_000, usize::MAX] {
        assert_eq!(idx.search_shared(&vecs[0], k).len(), 300);
        assert_eq!(idx.search_filtered(&vecs[0], k, &group_is(1)).len(), 150);
    }
}
