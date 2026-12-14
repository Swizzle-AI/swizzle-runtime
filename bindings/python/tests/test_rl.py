import http.server
import json
import threading
import unittest

from swizzle.rl import (
    GRPORolloutWorker,
    SwizzleRLClient,
    compute_grpo_advantages,
    parse_prometheus_metrics,
)


class _MockSwizzleHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/metrics":
            body = (
                "# TYPE swizzle:rl_rollout_batches_total counter\n"
                "swizzle:rl_rollout_batches_total 3\n"
                "swizzle:rl_rollout_tokens_seconds 612.5\n"
                "swizzle:receipts_verified_total 7\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/v1/rl/rollout":
            prompts = req.get("prompts", [])
            group_size = req.get("group_size", 1)
            base_seed = req.get("seed", 0)
            groups = []
            for p_idx, text in enumerate(prompts):
                trajs = []
                for g_idx in range(group_size):
                    trajs.append(
                        {
                            "group_index": g_idx,
                            "seed": base_seed + p_idx * 100 + g_idx,
                            "text": f"ans-{p_idx}-{g_idx}:{text}",
                            "finish_reason": "stop",
                            "prompt_ids": [1, 2, 3],
                            "output_ids": [10 + g_idx, 20],
                            "logprobs": [-0.1 * (g_idx + 1), -0.05],
                            "trajectory_blake3": f"{p_idx:032x}{g_idx:032x}",
                            "timings": {"ttft_ms": 4.2, "decode_ms": 12.0},
                        }
                    )
                groups.append(
                    {
                        "prompt_index": p_idx,
                        "prompt_tokens": 3,
                        "trajectories": trajs,
                    }
                )
            resp = {
                "object": "swizzle.rl.rollout_batch",
                "model": "pragna-1b-q4_k_m",
                "backend": "cuda",
                "base_seed": base_seed,
                "group_size": group_size,
                "groups": groups,
                "summary": {
                    "total_prompts": len(prompts),
                    "total_trajectories": len(prompts) * group_size,
                    "total_output_tokens": len(prompts) * group_size * 2,
                    "wall_ms": 15.0,
                    "rollout_tokens_per_sec": 533.3,
                },
            }
        elif self.path == "/v1/receipts/verify":
            resp = {
                "valid": True,
                "receipt_hash": "a" * 64,
                "signed": True,
                "rerun": bool(req.get("rerun", False)),
            }
        else:
            self.send_response(404)
            self.end_headers()
            return

        body = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestSwizzleRL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSwizzleHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_grpo_advantages_normalization_and_zero_variance(self):
        adv = compute_grpo_advantages([0.0, 1.0, 1.0, 1.0], group_size=2)
        self.assertLess(adv[0], 0.0)
        self.assertGreater(adv[1], 0.0)
        self.assertAlmostEqual(adv[0] + adv[1], 0.0, places=6)
        self.assertEqual(adv[2], 0.0)
        self.assertEqual(adv[3], 0.0)

    def test_parse_prometheus_metrics(self):
        parsed = parse_prometheus_metrics(
            "# HELP x test\nswizzle:rl_rollout_tokens_total 42\n"
        )
        self.assertEqual(parsed["swizzle:rl_rollout_tokens_total"], 42.0)

    def test_rollout_worker_verify_and_metrics_roundtrip(self):
        client = SwizzleRLClient(base_url=f"http://127.0.0.1:{self.port}")
        worker = GRPORolloutWorker(client, group_size=4, max_tokens=64)
        out = worker.step(
            prompts=["2+2=?", "capital of India?"],
            reward_fn=lambda _p, t: 1.0 if t.group_index % 2 == 0 else 0.0,
            seed=42,
        )
        self.assertEqual(len(out["trajectories"]), 8)
        self.assertEqual(len(out["advantages"]), 8)
        self.assertAlmostEqual(sum(out["advantages"][:4]), 0.0, places=6)

        v = client.verify_receipt({"receipt": 1}, rerun=False)
        self.assertTrue(v["valid"])

        m = client.scrape_metrics()
        self.assertEqual(m["swizzle:rl_rollout_batches_total"], 3.0)
        self.assertEqual(m["swizzle:rl_rollout_tokens_seconds"], 612.5)


if __name__ == "__main__":
    unittest.main()
