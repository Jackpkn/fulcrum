pub mod c_abi;
pub mod region;
pub mod ring;
pub mod seqlock;

pub use region::{
    BlackboardLayout, CMD_RING_CAP, DeltaLogSnapshot, ObjectTableSnapshot, SHM_MAGIC, SHM_VERSION,
    ShmBus, SkillTableSnapshot,
};

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::{CommandOp, CommandPacket, CommandReceipt, ObjectKey, RobotTelemetry};
    use std::time::Instant;

    #[test]
    fn shm_seqlock_and_ring_sub_microsecond_roundtrip() {
        let path = std::env::temp_dir().join(format!("fulcrum_shm_test_{}.bin", std::process::id()));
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
            assert!(server.push_receipt(rec));
            let got_rec = client.pop_receipt().expect("receipt");
            assert_eq!(got_rec.cmd_id, i + 1);
        }
        let avg_ns = t0.elapsed().as_nanos() / (iters as u128);
        let snap = client.read_telemetry();
        assert_eq!(snap.timestamp_ns, 1_234_567);
        assert!(avg_ns < 5_000, "expected sub-5us roundtrip, got {avg_ns} ns");
    }
}
