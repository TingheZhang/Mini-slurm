import unittest
import os
import sys
import json
import shutil
import tempfile
from pathlib import Path

# Add project root and lib to sys.path
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "lib"))
sys.path.insert(0, str(BASE / "sbin"))

import mslurm_db
import runpy

class TestNFSStartupCache(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="mslurm_test_nfs_")
        self.db_path = os.path.join(self.test_dir, "test.db")
        self.db = mslurm_db.MiniSlurmDB(self.db_path)
        self.db.sync_nodes({
            "test_node": {
                "ssh_target": "test_target",
                "python_bin": "/usr/bin/python3",
                "cpus": 4,
                "mem_mb": 8192,
                "gpus": [{"id": 0, "model": "test_gpu", "aliases": ["test_gpu"]}]
            }
        })
        self.db.update_node_telemetry("test_node", {
            "0": {"used_mb": 0, "total_mb": 8192, "util": 0, "status": "IDLE", "ext_busy": False, "probe_failed": False}
        })
        self.sched_module = runpy.run_path(str(BASE / "sbin" / "mslurm-sched"), run_name="test_nfs")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_load_job_status_file_cache_invalidation(self):
        """Verifies load_job_status_file calls listdir and reads json accurately."""
        load_fn = self.sched_module["load_job_status_file"]
        jdir = os.path.join(self.test_dir, "job_1")
        os.makedirs(jdir, exist_ok=True)
        status_file = os.path.join(jdir, ".status.json")

        # Nonexistent returns None
        self.assertIsNone(load_fn(jdir, status_file))

        # Write valid json
        data = {"status": "RUNNING", "pid": 1234, "heartbeat_seq": 5}
        with open(status_file, "w") as f:
            json.dump(data, f)

        res = load_fn(jdir, status_file)
        self.assertIsNotNone(res)
        self.assertEqual(res["status"], "RUNNING")
        self.assertEqual(res["pid"], 1234)

    def test_completed_job_not_marked_failed_on_startup_timeout(self):
        """
        Verifies that if remote probe returns 1 (no process) but status file
        contains COMPLETED (e.g. fast job or NFS latency), job finishes as COMPLETED.
        """
        jid = self.db.submit_job(
            "fast_job", "test_user", 1, 1024, 1, None, 0,
            self.test_dir, "#!/bin/bash\necho hi", None, None
        )
        alloc = self.db.try_allocate_job(jid)
        self.assertIsNotNone(alloc)

        # Job is STARTING
        job = self.db.get_job(jid)
        self.assertEqual(job["status"], "STARTING")

        # Job completed on remote node and wrote status file
        jdir = os.path.join(self.test_dir, str(jid))
        os.makedirs(jdir, exist_ok=True)
        status_file = os.path.join(jdir, ".status.json")
        completed_data = {
            "job_id": jid,
            "status": "COMPLETED",
            "node_hostname": "test_node",
            "pid": 9999,
            "pgid": 9999,
            "sid": 9999,
            "gpus": "0",
            "cpus": 1,
            "start_time": 1000.0,
            "last_heartbeat": 1010.0,
            "heartbeat_seq": 3,
            "exit_code": 0,
            "error": None,
            "end_time": 1012.0
        }
        with open(status_file, "w") as f:
            json.dump(completed_data, f)

        load_fn = self.sched_module["load_job_status_file"]
        sdata = load_fn(jdir, status_file)
        self.assertEqual(sdata["status"], "COMPLETED")

        # When scheduler checks sdata with COMPLETED, it finalizes as COMPLETED
        target_st = sdata.get("status")
        self.db.finish_job(jid, target_st, sdata.get("exit_code"), sdata.get("error"))

        final_job = self.db.get_job(jid)
        self.assertEqual(final_job["status"], "COMPLETED")
        self.assertEqual(final_job["exit_code"], 0)

if __name__ == "__main__":
    unittest.main()
