pub mod c_abi;
pub mod region;
pub mod ring;
pub mod seqlock;

pub use region::{
    BlackboardLayout, BusStalled, CANCEL_SLOTS, CMD_RING_CAP, ClusterTableSnapshot,
    DeltaLogSnapshot, ObjectTableSnapshot, RECEIPT_HISTORY_CAP, ReceiptHistorySnapshot, SHM_MAGIC,
    SHM_VERSION, STALL_TIMEOUT, ShmBus, SkillTableSnapshot, TraceRingSnapshot,
};

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::{CommandOp, CommandPacket, CommandReceipt, ObjectKey, RobotTelemetry};
    use std::time::Instant;

    #[test]
    fn shm_seqlock_and_ring_sub_microsecond_roundtrip() {
        let path =
            std::env::temp_dir().join(format!("fulcrum_shm_test_{}.bin", std::process::id()));
        let server = ShmBus::create(&path, true).expect("create shm");
        let client = ShmBus::attach(&path).expect("attach shm");

        let mut telem = RobotTelemetry::default();
        telem.timestamp_ns = 1_234_567;
        telem.ee_pos = [0.45, 0.12, 0.28];
        server.publish_telemetry(&telem);

        let iters = 10_000u64;
        let t0 = Instant::now();
        for i in 0..iters {
            let mut cmd = CommandPacket::default();
            cmd.cmd_id = i + 1;
            cmd.op = CommandOp::Pick as u32;
            cmd.primary = ObjectKey::from_label("mug", 1);
            assert!(client.push_command(cmd));
            let got = server.pop_command().expect("cmd");
            assert_eq!(got.cmd_id, i + 1);

            let mut rec = CommandReceipt::default();
            rec.cmd_id = got.cmd_id;
            rec.ok = 1;
            server.publish_receipt(rec);
            let got_rec = client.find_receipt(i + 1).unwrap().expect("receipt");
            assert_eq!(got_rec.cmd_id, i + 1);
        }
        let avg_ns = t0.elapsed().as_nanos() / (iters as u128);
        let snap = client.read_telemetry();
        assert_eq!(snap.timestamp_ns, 1_234_567);
        let mut tr = fulcrum_types::CommandTrace::default();
        tr.cmd_id = 99;
        tr.ok = 1;
        tr.tick_avg_us = 42;
        tr.set_fault_link_name("hand");
        tr.push_stage("pre_grasp", 1200, 180);
        server.publish_trace(&tr);
        let tsnap = client.read_traces();
        assert_eq!(tsnap.write_seq, 1);
        assert_eq!(tsnap.traces[0].cmd_id, 99);
        assert_eq!(tsnap.traces[0].fault_link_str(), "hand");
        assert!(
            avg_ns < 5_000,
            "expected sub-5us roundtrip, got {avg_ns} ns"
        );
    }

    #[test]
    fn multi_client_submit_orders_ids_reclaims_dead_lock_and_cancels() {
        use std::sync::atomic::Ordering;
        let path = std::env::temp_dir().join(format!("fulcrum_shm_mp_{}.bin", std::process::id()));
        let server = ShmBus::create(&path, true).expect("create shm");
        let client = ShmBus::attach(&path).expect("attach");

        // A client that died while holding the producer lock must not wedge the bus.
        let mut dead = std::process::Command::new("true").spawn().expect("spawn");
        let dead_pid = u64::from(dead.id());
        dead.wait().expect("wait");
        server.layout().push_lock.store(dead_pid, Ordering::Release);
        let a = client
            .submit_command(CommandPacket::default())
            .expect("lock reclaimed");
        let b = client
            .submit_command(CommandPacket::default())
            .expect("submit");
        assert!(b > a);
        // Ring order equals id order.
        assert_eq!(server.pop_command().map(|c| c.cmd_id), Some(a));
        assert_eq!(server.pop_command().map(|c| c.cmd_id), Some(b));

        // Receipts stay readable by any number of clients (non-consuming).
        server.publish_receipt(CommandReceipt {
            cmd_id: a,
            ok: 1,
            ..Default::default()
        });
        assert_eq!(client.find_receipt(a).unwrap().map(|r| r.ok), Some(1));
        assert_eq!(client.find_receipt(a).unwrap().map(|r| r.ok), Some(1));
        assert!(client.find_receipt(b).unwrap().is_none());

        // Per-command cancel and the emergency-stop watermark.
        assert!(!server.is_cancelled(b));
        client.request_cancel(b);
        assert!(server.is_cancelled(b) && !server.is_cancelled(a));
        let estop = client.alloc_cmd_id();
        client.cancel_all_before(estop);
        assert!(server.is_cancelled(a) && !server.is_cancelled(estop) && !server.is_cancelled(0));
    }
}
