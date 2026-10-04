import sqlite3
import json
import time
import os
import shutil

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    name TEXT PRIMARY KEY,
    ssh_target TEXT,
    python_bin TEXT,
    total_cpus INTEGER,
    total_mem_mb INTEGER,
    gpu_count INTEGER,
    gpu_info TEXT,
    status TEXT DEFAULT 'UP',
    last_heartbeat REAL,
    gpu_telemetry TEXT,
    telemetry_updated_at REAL,
    gpu_busy_threshold_mb INTEGER,
    gpu_busy_threshold_ratio REAL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    user TEXT,
    status TEXT DEFAULT 'PENDING',
    req_cpus INTEGER DEFAULT 1 CHECK (req_cpus >= 1),
    req_mem_mb INTEGER DEFAULT 8192 CHECK (req_mem_mb >= 1),
    req_gpus INTEGER DEFAULT 0 CHECK (req_gpus >= 0),
    gres_model TEXT,
    req_nodelist TEXT,
    req_constraint TEXT,
    time_limit_sec INTEGER DEFAULT 0 CHECK (time_limit_sec >= 0),
    chdir TEXT,
    script_content TEXT,
    script_path TEXT,
    stdout_path TEXT,
    stderr_path TEXT,
    allocated_node TEXT,
    allocated_cpus INTEGER DEFAULT 0,
    allocated_gpus TEXT,
    remote_pid INTEGER,
    remote_pgid INTEGER,
    exit_code INTEGER,
    submit_time REAL,
    dispatch_time REAL,
    start_time REAL,
    end_time REAL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS gpu_allocations (
    node_name TEXT,
    gpu_id INTEGER,
    job_id INTEGER,
    PRIMARY KEY (node_name, gpu_id)
);

CREATE TABLE IF NOT EXISTS cpu_mem_allocations (
    node_name TEXT PRIMARY KEY,
    allocated_cpus INTEGER DEFAULT 0 CHECK (allocated_cpus >= 0),
    allocated_mem_mb INTEGER DEFAULT 0 CHECK (allocated_mem_mb >= 0)
);
"""

def get_gpu_busy_threshold_mb(total_mb=None, configured_threshold=None, configured_ratio=None):
    """
    Returns the effective VRAM busy threshold in MB.
    1. If configured_ratio is explicitly given (e.g. 0.8 or 80), calculates int(total_mb * ratio).
    2. Else if configured_threshold (in MB) is explicitly given and > 0, returns int(configured_threshold).
    3. Otherwise, defaults dynamically to 80% of total_mb (ratio=0.8), but at least 1000 MB.
       If total_mb is unknown/zero, returns 1000 MB.
    """
    if configured_ratio is not None and isinstance(configured_ratio, (int, float)) and configured_ratio > 0:
        ratio = configured_ratio / 100.0 if configured_ratio > 1.0 else configured_ratio
        if total_mb is not None and isinstance(total_mb, (int, float)) and total_mb > 0:
            return max(1000, int(total_mb * ratio))

    if configured_threshold is not None and isinstance(configured_threshold, (int, float)) and configured_threshold > 0:
        return int(configured_threshold)

    # Default: dynamic 80% of total VRAM
    ratio = 0.8
    if total_mb is not None and isinstance(total_mb, (int, float)) and total_mb > 0:
        return max(1000, int(total_mb * ratio))
    return 1000

class MiniSlurmDB:
    def __init__(self, db_path="/home/lisy/mini-slurm/var/mslurm.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_db()

    def get_conn(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def init_db(self):
        conn = self.get_conn()
        try:
            with conn:
                # executescript commits pending transactions; keep recovery,
                # table creation and copying in one explicit transaction.
                conn.execute("BEGIN IMMEDIATE")
                for statement in SCHEMA.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                self._migrate_schema(conn)
        finally:
            conn.close()

    def _migrate_schema(self, conn):
        # Recovery tables may contain the only copy of historical data.
        for table, old_table in (("jobs", "_jobs_old"), ("cpu_mem_allocations", "_cma_old")):
            old_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (old_table,)
            ).fetchone()
            if not old_exists:
                continue
            current_count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            old_count = conn.execute(f"SELECT COUNT(*) FROM {old_table}").fetchone()[0]
            if current_count and old_count:
                raise RuntimeError(
                    f"Recovery conflict: {table} and {old_table} both contain rows; "
                    "both tables preserved. Reconcile them before retrying."
                )
            if old_count:
                conn.execute(f"DROP TABLE {table}")
                conn.execute(f"ALTER TABLE {old_table} RENAME TO {table}")
            else:
                conn.execute(f"DROP TABLE {old_table}")

        # 1. Ensure jobs table has CHECK constraints and dispatch_time
        jobs_row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone()
        if jobs_row and "CHECK" not in jobs_row[0].upper():
            col_rows = conn.execute("PRAGMA table_info(jobs)").fetchall()
            cols = [r[1] for r in col_rows]
            
            # Sanitize expressions for CHECK constraints so legacy bad data is normalized
            select_cols = []
            for c in cols:
                if c == 'req_cpus':
                    select_cols.append("MAX(1, req_cpus) AS req_cpus")
                elif c == 'req_mem_mb':
                    select_cols.append("MAX(1, req_mem_mb) AS req_mem_mb")
                elif c == 'req_gpus':
                    select_cols.append("MAX(0, req_gpus) AS req_gpus")
                elif c == 'time_limit_sec':
                    select_cols.append("MAX(0, time_limit_sec) AS time_limit_sec")
                else:
                    select_cols.append(c)
            col_list = ", ".join(cols)
            select_list = ", ".join(select_cols)

            conn.execute("ALTER TABLE jobs RENAME TO _jobs_old;")
            conn.execute("""
                CREATE TABLE jobs (
                    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    user TEXT,
                    status TEXT DEFAULT 'PENDING',
                    req_cpus INTEGER DEFAULT 1 CHECK (req_cpus >= 1),
                    req_mem_mb INTEGER DEFAULT 8192 CHECK (req_mem_mb >= 1),
                    req_gpus INTEGER DEFAULT 0 CHECK (req_gpus >= 0),
                    gres_model TEXT,
                    req_nodelist TEXT,
                    req_constraint TEXT,
                    time_limit_sec INTEGER DEFAULT 0 CHECK (time_limit_sec >= 0),
                    chdir TEXT,
                    script_content TEXT,
                    script_path TEXT,
                    stdout_path TEXT,
                    stderr_path TEXT,
                    allocated_node TEXT,
                    allocated_cpus INTEGER DEFAULT 0,
                    allocated_gpus TEXT,
                    remote_pid INTEGER,
                    remote_pgid INTEGER,
                    exit_code INTEGER,
                    submit_time REAL,
                    dispatch_time REAL,
                    start_time REAL,
                    end_time REAL,
                    error_message TEXT
                );
            """)
            conn.execute(f"INSERT INTO jobs ({col_list}) SELECT {select_list} FROM _jobs_old;")
            conn.execute("DROP TABLE _jobs_old;")

        # Ensure dispatch_time and req_nodelist columns exist
        cols = [r[1] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()]
        if "dispatch_time" not in cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN dispatch_time REAL")
        if "req_nodelist" not in cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN req_nodelist TEXT")
        if "req_constraint" not in cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN req_constraint TEXT")

        # 2. Ensure cpu_mem_allocations has CHECK constraints
        cma_row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='cpu_mem_allocations'").fetchone()
        if cma_row and "CHECK" not in cma_row[0].upper():
            conn.execute("ALTER TABLE cpu_mem_allocations RENAME TO _cma_old;")
            conn.execute("""
                CREATE TABLE cpu_mem_allocations (
                    node_name TEXT PRIMARY KEY,
                    allocated_cpus INTEGER DEFAULT 0 CHECK (allocated_cpus >= 0),
                    allocated_mem_mb INTEGER DEFAULT 0 CHECK (allocated_mem_mb >= 0)
                );
            """)
            conn.execute("INSERT INTO cpu_mem_allocations (node_name, allocated_cpus, allocated_mem_mb) SELECT node_name, MAX(0, allocated_cpus), MAX(0, allocated_mem_mb) FROM _cma_old;")
            conn.execute("DROP TABLE _cma_old;")

        # 3. Ensure nodes table has gpu_telemetry, telemetry_updated_at, gpu_busy_threshold_mb, and gpu_busy_threshold_ratio columns
        node_cols = [r[1] for r in conn.execute("PRAGMA table_info(nodes)").fetchall()]
        if "gpu_telemetry" not in node_cols:
            conn.execute("ALTER TABLE nodes ADD COLUMN gpu_telemetry TEXT")
        if "telemetry_updated_at" not in node_cols:
            conn.execute("ALTER TABLE nodes ADD COLUMN telemetry_updated_at REAL")
        if "gpu_busy_threshold_mb" not in node_cols:
            conn.execute("ALTER TABLE nodes ADD COLUMN gpu_busy_threshold_mb INTEGER")
        if "gpu_busy_threshold_ratio" not in node_cols:
            conn.execute("ALTER TABLE nodes ADD COLUMN gpu_busy_threshold_ratio REAL")
        if "is_reachable" not in node_cols:
            conn.execute("ALTER TABLE nodes ADD COLUMN is_reachable INTEGER DEFAULT 1")

    def update_node_telemetry(self, node_name, telemetry_dict, is_reachable=True):
        """Updates real-time physical GPU telemetry and reachability for a node."""
        now = time.time()
        reach_val = 1 if is_reachable else 0
        with self.get_conn() as conn:
            if is_reachable:
                conn.execute("""
                    UPDATE nodes
                    SET gpu_telemetry = ?, telemetry_updated_at = ?, last_heartbeat = ?, is_reachable = ?
                    WHERE name = ?
                """, (json.dumps(telemetry_dict), now, now, reach_val, node_name))
            else:
                conn.execute("""
                    UPDATE nodes
                    SET gpu_telemetry = ?, telemetry_updated_at = ?, is_reachable = ?
                    WHERE name = ?
                """, (json.dumps(telemetry_dict), now, reach_val, node_name))

    def sync_nodes(self, nodes_config):
        """
        Synchronizes nodes with nodes_config.
        Nodes marked enabled=False or removed from config will be set to DRAIN.
        """
        with self.get_conn() as conn:
            configured_names = set(nodes_config.keys())
            
            # 1. Update/insert configured nodes
            for name, cfg in nodes_config.items():
                is_enabled = cfg.get("enabled", True)
                st = "UP" if is_enabled else "DRAIN"
                gpus = cfg.get("gpus", [])
                threshold_mb = cfg.get("gpu_busy_threshold_mb")
                threshold_ratio = cfg.get("gpu_busy_threshold_ratio")
                conn.execute("""
                    INSERT INTO nodes (name, ssh_target, python_bin, total_cpus, total_mem_mb, gpu_count, gpu_info, status, last_heartbeat, gpu_busy_threshold_mb, gpu_busy_threshold_ratio)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        ssh_target=excluded.ssh_target,
                        python_bin=excluded.python_bin,
                        total_cpus=excluded.total_cpus,
                        total_mem_mb=excluded.total_mem_mb,
                        gpu_count=excluded.gpu_count,
                        gpu_info=excluded.gpu_info,
                        status=excluded.status,
                        gpu_busy_threshold_mb=excluded.gpu_busy_threshold_mb,
                        gpu_busy_threshold_ratio=excluded.gpu_busy_threshold_ratio
                """, (
                    name,
                    cfg.get("ssh_target", name),
                    cfg.get("python_bin", "python3"),
                    cfg.get("cpus", 16),
                    cfg.get("mem_mb", 64000),
                    len(gpus),
                    json.dumps(gpus),
                    st,
                    time.time(),
                    threshold_mb,
                    threshold_ratio
                ))
                conn.execute("""
                    INSERT INTO cpu_mem_allocations (node_name, allocated_cpus, allocated_mem_mb)
                    VALUES (?, 0, 0)
                    ON CONFLICT(node_name) DO NOTHING
                """, (name,))

            # 2. Nodes in DB but not in nodes_config -> DRAIN
            all_db_nodes = [r[0] for r in conn.execute("SELECT name FROM nodes").fetchall()]
            for db_n in all_db_nodes:
                if db_n not in configured_names:
                    conn.execute("UPDATE nodes SET status = 'DRAIN' WHERE name = ?", (db_n,))

    def submit_job(self, name, user, req_cpus, req_mem_mb, req_gpus, gres_model,
                   time_limit_sec, chdir, script_content, stdout_path, stderr_path,
                   req_nodelist=None, req_constraint=None):
        if req_cpus < 1:
            raise ValueError(f"req_cpus must be >= 1, got {req_cpus}")
        if req_mem_mb < 1:
            raise ValueError(f"req_mem_mb must be >= 1, got {req_mem_mb}")
        if req_gpus < 0:
            raise ValueError(f"req_gpus must be >= 0, got {req_gpus}")
        if time_limit_sec < 0:
            raise ValueError(f"time_limit_sec must be >= 0, got {time_limit_sec}")

        if req_nodelist is not None:
            req_nodelist = req_nodelist.strip()
            if not req_nodelist:
                raise ValueError("Option --nodelist/-w cannot be empty")
            requested_nodes = [n.strip() for n in req_nodelist.split(",") if n.strip()]
            if not requested_nodes:
                raise ValueError("Option --nodelist/-w must contain at least one valid node name")
            with self.get_conn() as conn:
                known_nodes = set(r[0] for r in conn.execute("SELECT name FROM nodes").fetchall())
            if known_nodes:
                for node in requested_nodes:
                    if node not in known_nodes:
                        raise ValueError(f"Invalid node '{node}': not found in cluster nodes {sorted(list(known_nodes))}")

        if req_constraint is not None:
            req_constraint = req_constraint.strip()
            if not req_constraint:
                raise ValueError("Option --constraint/-C cannot be empty")

        now = time.time()
        with self.get_conn() as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO jobs (
                    name, user, status, req_cpus, req_mem_mb, req_gpus, gres_model,
                    req_nodelist, req_constraint, time_limit_sec, chdir, script_content, stdout_path, stderr_path,
                    submit_time
                ) VALUES (?, ?, 'PENDING', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                name, user, req_cpus, req_mem_mb, req_gpus, gres_model,
                req_nodelist, req_constraint, time_limit_sec, chdir, script_content, stdout_path, stderr_path, now
            ))
            job_id = cur.lastrowid
            return job_id

    def get_pending_jobs(self):
        with self.get_conn() as conn:
            rows = conn.execute("""
                SELECT * FROM jobs WHERE status = 'PENDING' ORDER BY submit_time ASC
            """).fetchall()
            return [dict(r) for r in rows]

    def try_allocate_job(self, job_id):
        """Atomic reservation of CPU, RAM, and GPU for a pending job."""
        with self.get_conn() as conn:
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            now = time.time()
            
            job = cur.execute("SELECT * FROM jobs WHERE job_id = ? AND status = 'PENDING'", (job_id,)).fetchone()
            if not job:
                return None
            
            req_cpus = job["req_cpus"]
            req_mem_mb = job["req_mem_mb"]
            req_gpus = job["req_gpus"]
            gres_model = job["gres_model"]
            req_nodelist = job["req_nodelist"] if "req_nodelist" in job.keys() else None
            req_constraint = job["req_constraint"] if "req_constraint" in job.keys() else None

            # Only candidate nodes that are strictly UP and reachable
            nodes = cur.execute("SELECT * FROM nodes WHERE status = 'UP' AND (is_reachable IS NULL OR is_reachable = 1)").fetchall()
            
            for node in nodes:
                node_name = node["name"]
                total_cpus = node["total_cpus"]
                total_mem = node["total_mem_mb"]

                # 1. Nodelist filter: if specified, node_name must match one of the allowed nodes
                if req_nodelist:
                    allowed_nodes = [n.strip().lower() for n in req_nodelist.split(",") if n.strip()]
                    if node_name.lower().strip() not in allowed_nodes:
                        continue

                # 2. Hardware / constraint filter: if req_constraint specified,
                # node must match either directly by node_name or have matching GPU model / alias
                if req_constraint:
                    req_c = req_constraint.lower().strip()
                    node_matches_c = False
                    if req_c == node_name.lower().strip():
                        node_matches_c = True
                    else:
                        node_gpus = json.loads(node["gpu_info"]) if node["gpu_info"] else []
                        for g in node_gpus:
                            g_model = g.get("model", "").lower().strip()
                            aliases = [a.lower().strip() for a in g.get("aliases", [])] + [g_model]
                            if req_c in aliases:
                                node_matches_c = True
                                break
                    if not node_matches_c:
                        continue

                # 3. Model filter (if gres_model specified and no req_constraint)
                if gres_model and not req_constraint:
                    req_m = gres_model.lower().strip()
                    node_matches_m = False
                    if req_m == node_name.lower().strip():
                        node_matches_m = True
                    else:
                        node_gpus = json.loads(node["gpu_info"]) if node["gpu_info"] else []
                        for g in node_gpus:
                            g_model = g.get("model", "").lower().strip()
                            aliases = [a.lower().strip() for a in g.get("aliases", [])] + [g_model]
                            if req_m in aliases:
                                node_matches_m = True
                                break
                    if not node_matches_m:
                        continue

                # Check current allocated CPU/RAM
                alloc = cur.execute("SELECT allocated_cpus, allocated_mem_mb FROM cpu_mem_allocations WHERE node_name = ?", (node_name,)).fetchone()
                cur_cpus = alloc["allocated_cpus"] if alloc else 0
                cur_mem = alloc["allocated_mem_mb"] if alloc else 0

                if (cur_cpus + req_cpus) > total_cpus:
                    continue
                if (cur_mem + req_mem_mb) > total_mem:
                    continue

                # Check GPUs if needed
                allocated_gpu_ids = []
                if req_gpus > 0:
                    node_gpus = json.loads(node["gpu_info"])
                    eligible_gpus = []
                    for g in node_gpus:
                        g_model = g["model"].lower().strip()
                        aliases = [a.lower().strip() for a in g.get("aliases", [])] + [g_model]
                        # Must match gres_model if requested
                        if gres_model:
                            req_m = gres_model.lower().strip()
                            matched_m = (req_m == g_model) or (req_m in aliases) or (req_m == node_name.lower().strip())
                            if not matched_m:
                                continue
                        # Must ALSO match req_constraint if specified (and req_constraint is not node_name)
                        if req_constraint and req_constraint.lower().strip() != node_name.lower().strip():
                            req_c = req_constraint.lower().strip()
                            matched_c = (req_c == g_model) or (req_c in aliases)
                            if not matched_c:
                                continue
                        eligible_gpus.append(g["id"])
                    
                    if len(eligible_gpus) < req_gpus:
                        continue
                    
                    # Find which ones are currently free (both from Slurm allocations and external physical occupancy)
                    busy_gpus = [r[0] for r in cur.execute("SELECT gpu_id FROM gpu_allocations WHERE node_name = ?", (node_name,)).fetchall()]
                    
                    # Telemetry validation & freshness check (Fail-Closed)
                    node_dict = dict(node)
                    telemetry_raw = node_dict.get("gpu_telemetry")
                    telemetry_updated_at = node_dict.get("telemetry_updated_at")

                    # If telemetry is completely missing, unrecorded, or stale -> fail closed
                    if telemetry_raw is None or telemetry_updated_at is None:
                        continue
                    if (now - telemetry_updated_at > 60) or (telemetry_updated_at <= 1000):
                        continue

                    try:
                        telemetry = json.loads(telemetry_raw)
                        if not isinstance(telemetry, dict) or not telemetry:
                            continue
                    except Exception:
                        continue

                    unusable_gpus = set(busy_gpus)
                    for g in eligible_gpus:
                        g_str = str(g)
                        t_info = telemetry.get(g_str) if g_str in telemetry else telemetry.get(g)
                        if not isinstance(t_info, dict):
                            unusable_gpus.add(g)
                            continue
                        used_mb = t_info.get("used_mb")
                        total_mb = t_info.get("total_mb")
                        status = t_info.get("status")
                        node_thresh = node["gpu_busy_threshold_mb"] if "gpu_busy_threshold_mb" in node.keys() else None
                        node_ratio = node["gpu_busy_threshold_ratio"] if "gpu_busy_threshold_ratio" in node.keys() else None
                        threshold = t_info.get("threshold_mb") or get_gpu_busy_threshold_mb(total_mb, node_thresh, node_ratio)
                        if (
                            status in ("UNKNOWN", "ALLOCATED", "EXT_BUSY")
                            or (status is not None and status != "IDLE")
                            or not isinstance(used_mb, (int, float))
                            or used_mb > threshold
                            or t_info.get("ext_busy")
                            or t_info.get("probe_failed")
                        ):
                            unusable_gpus.add(g)

                    free_gpus = [gid for gid in eligible_gpus if gid not in unusable_gpus]
                    if len(free_gpus) < req_gpus:
                        continue
                    allocated_gpu_ids = free_gpus[:req_gpus]

                # Commit reservation
                cur.execute("""
                    UPDATE cpu_mem_allocations
                    SET allocated_cpus = allocated_cpus + ?, allocated_mem_mb = allocated_mem_mb + ?
                    WHERE node_name = ?
                """, (req_cpus, req_mem_mb, node_name))

                for gid in allocated_gpu_ids:
                    cur.execute("""
                        INSERT INTO gpu_allocations (node_name, gpu_id, job_id)
                        VALUES (?, ?, ?)
                    """, (node_name, gid, job_id))

                now = time.time()
                gpu_str = ",".join(str(g) for g in allocated_gpu_ids) if allocated_gpu_ids else ""
                cur.execute("""
                    UPDATE jobs
                    SET status = 'STARTING', allocated_node = ?, allocated_cpus = ?, allocated_gpus = ?, dispatch_time = ?
                    WHERE job_id = ?
                """, (node_name, req_cpus, gpu_str, now, job_id))

                conn.commit()
                return {
                    "job_id": job_id,
                    "node_name": node_name,
                    "ssh_target": node["ssh_target"],
                    "python_bin": node["python_bin"],
                    "allocated_gpus": allocated_gpu_ids,
                    "allocated_cpus": req_cpus,
                    "allocated_mem_mb": req_mem_mb,
                    "dispatch_time": now
                }
            return None

    def mark_job_running(self, job_id, pid, pgid):
        now = time.time()
        with self.get_conn() as conn:
            conn.execute("""
                UPDATE jobs
                SET status = 'RUNNING', remote_pid = ?, remote_pgid = ?, start_time = ?
                WHERE job_id = ? AND status = 'STARTING'
            """, (pid, pgid, now, job_id))

    def request_cancel(self, job_id):
        """
        Safely initiates cancellation:
        - If PENDING: cancels immediately and releases nothing (no resources held).
        - If STARTING/RUNNING: marks status='CANCEL_REQUESTED' (keeps resources reserved until confirmed).
        - If terminal: no-op.
        Returns: (action, job_dict) where action is 'CANCELLED', 'CANCEL_REQUESTED', or 'TERMINATED'
        """
        now = time.time()
        with self.get_conn() as conn:
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            job = cur.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not job:
                return None, None
            
            st = job["status"]
            if st in ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED"):
                return "TERMINATED", dict(job)
            
            if st == "PENDING":
                cur.execute("UPDATE jobs SET status = 'CANCELLED', exit_code = 130, end_time = ? WHERE job_id = ?", (now, job_id))
                conn.commit()
                return "CANCELLED", dict(job)
            
            # STARTING or RUNNING
            cur.execute("UPDATE jobs SET status = 'CANCEL_REQUESTED' WHERE job_id = ?", (job_id,))
            conn.commit()
            return "CANCEL_REQUESTED", dict(job)

    def finish_job(self, job_id, final_status, exit_code, error_msg=None):
        """
        Strictly idempotent job completion & resource release.
        Only transitions from active states ('PENDING', 'STARTING', 'RUNNING', 'CANCEL_REQUESTED').
        Guarantees resources are released EXACTLY ONCE.
        """
        now = time.time()
        with self.get_conn() as conn:
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            job = cur.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not job:
                return False
            
            current_st = job["status"]
            # IDEMPOTENCY GUARD: if already in a terminal state, DO NOT touch allocations!
            if current_st in ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED"):
                return False

            node_name = job["allocated_node"]
            cpus = job["allocated_cpus"] or 0
            mem = job["req_mem_mb"] or 0
            
            # Release resources strictly once
            if node_name:
                cur.execute("""
                    UPDATE cpu_mem_allocations
                    SET allocated_cpus = MAX(0, allocated_cpus - ?),
                        allocated_mem_mb = MAX(0, allocated_mem_mb - ?)
                    WHERE node_name = ?
                """, (cpus, mem, node_name))
                cur.execute("DELETE FROM gpu_allocations WHERE job_id = ?", (job_id,))

            cur.execute("""
                UPDATE jobs
                SET status = ?, exit_code = ?, error_message = ?, end_time = ?
                WHERE job_id = ?
            """, (final_status, exit_code, error_msg, now, job_id))
            conn.commit()
            return True

    def get_job(self, job_id):
        with self.get_conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, active_only=False, limit=50):
        with self.get_conn() as conn:
            if active_only:
                rows = conn.execute("""
                    SELECT * FROM jobs WHERE status IN ('PENDING', 'STARTING', 'RUNNING', 'CANCEL_REQUESTED')
                    ORDER BY job_id ASC
                """).fetchall()
            else:
                rows = conn.execute("""
                    SELECT * FROM jobs ORDER BY job_id DESC LIMIT ?
                """, (limit,)).fetchall()
            return [dict(r) for r in rows]

    def list_nodes(self):
        with self.get_conn() as conn:
            nodes = conn.execute("SELECT * FROM nodes ORDER BY name ASC").fetchall()
            now = time.time()
            res = []
            for n in nodes:
                d = dict(n)
                d["gpus"] = json.loads(d["gpu_info"])
                alloc = conn.execute("SELECT allocated_cpus, allocated_mem_mb FROM cpu_mem_allocations WHERE node_name = ?", (d["name"],)).fetchone()
                d["allocated_cpus"] = alloc["allocated_cpus"] if alloc else 0
                d["allocated_mem_mb"] = alloc["allocated_mem_mb"] if alloc else 0
                busy_gpus = [r[0] for r in conn.execute("SELECT gpu_id FROM gpu_allocations WHERE node_name = ?", (d["name"],)).fetchall()]
                d["busy_gpus"] = busy_gpus

                # Dynamic node state computation
                raw_st = d.get("status", "UP")
                is_reach = d.get("is_reachable")
                lh = d.get("last_heartbeat")
                if raw_st == "DRAIN":
                    d["status"] = "DRAIN"
                elif is_reach == 0:
                    d["status"] = "DOWN*"
                elif is_reach == 1:
                    d["status"] = "UP"
                elif lh is not None and (now - lh > 60):
                    d["status"] = "DOWN*"
                else:
                    d["status"] = raw_st

                # Parse real-time physical telemetry
                telemetry_raw = d.get("gpu_telemetry")
                telemetry_updated_at = d.get("telemetry_updated_at")
                telemetry = {}
                if telemetry_raw:
                    try:
                        telemetry = json.loads(telemetry_raw)
                        if not isinstance(telemetry, dict):
                            telemetry = {}
                    except Exception:
                        telemetry = {}
                d["telemetry"] = telemetry

                is_telemetry_valid = True
                if telemetry_raw is None or telemetry_updated_at is None:
                    is_telemetry_valid = False
                elif (now - telemetry_updated_at > 60) or (telemetry_updated_at <= 1000):
                    is_telemetry_valid = False

                ext_busy_gpus = []
                idle_gpus = []
                for g in d["gpus"]:
                    gid = g["id"]
                    if gid in busy_gpus:
                        continue
                    if not is_telemetry_valid:
                        continue
                    t_info = telemetry.get(str(gid)) or telemetry.get(gid)
                    if not isinstance(t_info, dict):
                        continue
                    used_mb = t_info.get("used_mb")
                    total_mb = t_info.get("total_mb")
                    status = t_info.get("status")
                    if t_info.get("probe_failed") or status == "UNKNOWN":
                        continue
                    
                    node_thresh = d.get("gpu_busy_threshold_mb")
                    node_ratio = d.get("gpu_busy_threshold_ratio")
                    threshold = t_info.get("threshold_mb") or get_gpu_busy_threshold_mb(total_mb, node_thresh, node_ratio)
                    
                    if t_info.get("ext_busy") or (isinstance(used_mb, (int, float)) and used_mb > threshold):
                        ext_busy_gpus.append(gid)
                    elif status == "IDLE" and isinstance(used_mb, (int, float)) and used_mb <= threshold:
                        idle_gpus.append(gid)

                d["ext_busy_gpus"] = ext_busy_gpus
                d["idle_gpus"] = idle_gpus
                res.append(d)
            return res

    def backup(self, backup_path):
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        with self.get_conn() as conn:
            bck = sqlite3.connect(backup_path)
            with bck:
                conn.backup(bck)
            bck.close()
