import unittest
from pathlib import Path

import pandas as pd

from part2.simulator import (
    RequestQueue,
    ServerPool,
    ServicePool,
    WaitingRequest,
    generate_arrival_times,
    load_replay_inputs,
    dispatch_next_waiting_request,
    dispatch_request,
    activate_ready_servers,
    simulate_replay,
    apply_target_servers
)

class InputLoaderTests(unittest.TestCase):
    def setUp(self):
        repository_root = Path(__file__).parents[2]
        examples = repository_root / "part1" / "outputs" / "examples"

        self.traffic_path = examples / "traffic.csv"
        self.forecast_path = examples / "forecasts.csv"

    def test_example_files_load(self):
        traffic, forecasts = load_replay_inputs(
            self.traffic_path,
            self.forecast_path,
        )

        self.assertEqual(len(traffic), 248)
        self.assertEqual(len(forecasts), 726)

        self.assertEqual(
            set(traffic["workload_id"]),
            {"steady_01", "bursty_02"},
        )

        self.assertEqual(
            set(forecasts["model"]),
            {"persistence", "linear", "tree"},
        )

    def test_forecast_horizon_is_three_minutes(self):
        _, forecasts = load_replay_inputs(
            self.traffic_path,
            self.forecast_path,
        )

        horizon = forecasts["target_minute"] - forecasts["prediction_time"]
        self.assertTrue(horizon.eq(3).all())

    def test_arrivals_preserve_request_counts_and_are_reproducible(self):
        traffic, _ = load_replay_inputs(
            self.traffic_path,
            self.forecast_path,
        )

        first = generate_arrival_times(traffic, seed=42)
        second = generate_arrival_times(traffic, seed=42)

        expected_count = int(traffic["request_count"].sum())

        self.assertEqual(len(first), expected_count)
        self.assertEqual(first["request_id"].nunique(), expected_count)

        pd.testing.assert_frame_equal(first, second)

    def test_arrivals_stay_inside_their_minute(self):
        traffic, _ = load_replay_inputs(
            self.traffic_path,
            self.forecast_path,
        )

        arrivals = generate_arrival_times(traffic, seed=42)

        for row in traffic.itertuples(index=False):
            request_times = arrivals.loc[
                arrivals["request_id"].str.startswith(
                    f"{row.workload_id}:{int(row.minute)}:"
                ),
                "arrival_time_seconds",
            ]

            self.assertTrue(
                request_times.ge(int(row.minute) * 60).all()
            )
            self.assertTrue(
                request_times.lt((int(row.minute) + 1) * 60).all()
            )

class ServerPoolTests(unittest.TestCase):
    def test_servers_become_active_after_startup_delay(self):
        pool = ServerPool(
            initial_active_servers=1,
            minimum_servers=1,
            startup_delay_seconds=180,
        )

        pool.scale_to(2, current_time=0)

        self.assertEqual(pool.active_servers, 1)
        self.assertEqual(pool.starting_servers, 1)

        pool.activate_ready_servers(current_time=179)

        self.assertEqual(pool.active_servers, 1)
        self.assertEqual(pool.starting_servers, 1)

        pool.activate_ready_servers(current_time=180)

        self.assertEqual(pool.active_servers, 2)
        self.assertEqual(pool.starting_servers, 0)

    def test_scaling_down_cancels_pending_servers_first(self):
        pool = ServerPool(
            initial_active_servers=1,
            minimum_servers=1,
            startup_delay_seconds=180,
        )

        pool.scale_to(3, current_time=0)
        self.assertEqual(pool.starting_servers, 2)

        pool.scale_to(1, current_time=60)

        self.assertEqual(pool.active_servers, 1)
        self.assertEqual(pool.starting_servers, 0)

class RequestQueueTests(unittest.TestCase):
    def test_queue_is_fifo(self):
        queue = RequestQueue(timeout_seconds=60)

        queue.add(WaitingRequest("first", 0))
        queue.add(WaitingRequest("second", 1))

        first = queue.pop_next(current_time=2)
        second = queue.pop_next(current_time=2)

        self.assertEqual(first.request_id, "first")
        self.assertEqual(second.request_id, "second")
        self.assertEqual(len(queue), 0)

    def test_expired_requests_are_dropped(self):
        queue = RequestQueue(timeout_seconds=60)

        queue.add(WaitingRequest("old", 0))
        queue.add(WaitingRequest("new", 10))

        queue.expire_requests(current_time=60)

        self.assertEqual(queue.dropped_request_ids, ["old"])
        self.assertEqual(queue.request_ids(), ["new"])
        self.assertEqual(len(queue), 1)

    def test_expired_request_is_not_returned(self):
        queue = RequestQueue(timeout_seconds=60)

        queue.add(WaitingRequest("expired", 0))

        result = queue.pop_next(current_time=60)

        self.assertIsNone(result)
        self.assertEqual(queue.dropped_request_ids, ["expired"])

class ServicePoolTests(unittest.TestCase):
    def test_busy_server_cannot_accept_two_requests(self):
        pool = ServicePool(
            active_servers=1,
            service_time_seconds=1,
        )

        first = pool.assign_if_available(current_time=0)
        second = pool.assign_if_available(current_time=0.5)
        third = pool.assign_if_available(current_time=1)

        self.assertEqual(first, (0, 1.0))
        self.assertIsNone(second)
        self.assertEqual(third, (0, 2.0))

    def test_multiple_servers_can_serve_simultaneously(self):
        pool = ServicePool(
            active_servers=2,
            service_time_seconds=1,
        )

        first = pool.assign_if_available(current_time=0)
        second = pool.assign_if_available(current_time=0)
        third = pool.assign_if_available(current_time=0)

        self.assertEqual(first, (0, 1.0))
        self.assertEqual(second, (1, 1.0))
        self.assertIsNone(third)

    def test_only_idle_servers_are_removed(self):
        pool = ServicePool(
            active_servers=2,
            service_time_seconds=1,
        )

        pool.assign_if_available(current_time=0)

        removed = pool.remove_idle_servers(
            count=1,
            current_time=0,
        )

        self.assertEqual(removed, 1)
        self.assertEqual(pool.active_servers, 1)

        removed_busy = pool.remove_idle_servers(
            count=1,
            current_time=0,
        )

        self.assertEqual(removed_busy, 0)
        self.assertEqual(pool.active_servers, 1)

class DispatchTests(unittest.TestCase):
    def test_request_is_served_when_server_is_available(self):
        service_pool = ServicePool(
            active_servers=1,
            service_time_seconds=1,
        )
        request_queue = RequestQueue(timeout_seconds=60)

        request = WaitingRequest("request-1", 0.0)

        result = dispatch_request(
            request,
            current_time=0.0,
            service_pool=service_pool,
            request_queue=request_queue,
        )

        self.assertEqual(result["server_index"], 0)
        self.assertEqual(result["completion_time"], 1.0)
        self.assertEqual(len(request_queue), 0)

    def test_busy_server_sends_request_to_queue(self):
        service_pool = ServicePool(
            active_servers=1,
            service_time_seconds=1,
        )
        request_queue = RequestQueue(timeout_seconds=60)

        first = WaitingRequest("request-1", 0.0)
        second = WaitingRequest("request-2", 0.5)

        dispatch_request(
            first,
            current_time=0.0,
            service_pool=service_pool,
            request_queue=request_queue,
        )

        result = dispatch_request(
            second,
            current_time=0.5,
            service_pool=service_pool,
            request_queue=request_queue,
        )

        self.assertIsNone(result)
        self.assertEqual(request_queue.request_ids(), ["request-2"])

    def test_queued_request_is_served_when_server_frees_up(self):
        service_pool = ServicePool(
            active_servers=1,
            service_time_seconds=1,
        )
        request_queue = RequestQueue(timeout_seconds=60)

        first = WaitingRequest("request-1", 0.0)
        second = WaitingRequest("request-2", 0.5)

        dispatch_request(first, 0.0, service_pool, request_queue)
        dispatch_request(second, 0.5, service_pool, request_queue)

        result = dispatch_next_waiting_request(
            current_time=1.0,
            service_pool=service_pool,
            request_queue=request_queue,
        )

        self.assertEqual(result["request"].request_id, "request-2")
        self.assertEqual(result["completion_time"], 2.0)
        self.assertEqual(len(request_queue), 0)

class SynchronizationTests(unittest.TestCase):
    def test_ready_servers_are_added_to_service_pool(self):
        server_pool = ServerPool(
            initial_active_servers=1,
            minimum_servers=1,
            startup_delay_seconds=180,
        )
        service_pool = ServicePool(
            active_servers=1,
            service_time_seconds=1,
        )

        server_pool.scale_to(2, current_time=0)

        before_ready = activate_ready_servers(
            server_pool,
            service_pool,
            current_time=179,
        )

        self.assertEqual(before_ready, 0)
        self.assertEqual(service_pool.active_servers, 1)

        after_ready = activate_ready_servers(
            server_pool,
            service_pool,
            current_time=180,
        )

        self.assertEqual(after_ready, 1)
        self.assertEqual(service_pool.active_servers, 2)

class TargetApplicationTests(unittest.TestCase):
    def test_scale_up_then_cancel_pending_startups(self):
        server_pool = ServerPool(
            initial_active_servers=1,
            minimum_servers=1,
            startup_delay_seconds=180,
        )
        service_pool = ServicePool(
            active_servers=1,
            service_time_seconds=1,
        )

        result = apply_target_servers(
            target_servers=3,
            server_pool=server_pool,
            service_pool=service_pool,
            current_time=0,
        )

        self.assertEqual(result["active_servers"], 1)
        self.assertEqual(result["starting_servers"], 2)

        result = apply_target_servers(
            target_servers=1,
            server_pool=server_pool,
            service_pool=service_pool,
            current_time=60,
        )

        self.assertEqual(result["active_servers"], 1)
        self.assertEqual(result["starting_servers"], 0)

    def test_ready_servers_can_later_be_removed(self):
        server_pool = ServerPool(
            initial_active_servers=1,
            minimum_servers=1,
            startup_delay_seconds=180,
        )
        service_pool = ServicePool(
            active_servers=1,
            service_time_seconds=1,
        )

        apply_target_servers(
            target_servers=2,
            server_pool=server_pool,
            service_pool=service_pool,
            current_time=0,
        )

        result = apply_target_servers(
            target_servers=2,
            server_pool=server_pool,
            service_pool=service_pool,
            current_time=180,
        )

        self.assertEqual(result["active_servers"], 2)
        self.assertEqual(result["starting_servers"], 0)

        result = apply_target_servers(
            target_servers=1,
            server_pool=server_pool,
            service_pool=service_pool,
            current_time=180,
        )

        self.assertEqual(result["active_servers"], 1)
        self.assertEqual(result["starting_servers"], 0)

class DispatchCadenceTests(unittest.TestCase):
    def test_queued_requests_are_served_without_minute_boundary_delay(self):
        traffic = pd.DataFrame(
            [
                {
                    "workload_id": "dispatch_test",
                    "minute": 0,
                    "request_count": 20,
                    "split": "validation",
                }
            ]
        )

        forecasts = pd.DataFrame(
            [
                {
                    "workload_id": "dispatch_test",
                    "prediction_time": 0,
                    "target_minute": 3,
                    "model": "tree",
                    "predicted_count": 1,
                }
            ]
        )

        config = {
            "capacity_per_server_per_minute": 60,
            "service_time_seconds": 1.0,
            "startup_delay_minutes": 3,
            "request_timeout_seconds": 60,
            "slo_seconds": 5,
            "initial_active_servers": 1,
            "minimum_servers": 1,
            "arrival_mode": "uniform",
            "random_seed": 42,
        }

        result = simulate_replay(
            traffic=traffic,
            forecasts=forecasts,
            config=config,
            policy="forecast",
            workload_id="dispatch_test",
            model="tree",
            run_id="dispatch-cadence-test",
        )

        outcomes = result["request_outcomes"]

        self.assertTrue(outcomes["status"].eq("completed").all())
        self.assertLess(
            outcomes["response_time_seconds"].max(),
            5.0,
        )

    def test_headroom_policy_starts_extra_server(self):
        traffic = pd.DataFrame(
            [
                {
                    "workload_id": "headroom_test",
                    "minute": 0,
                    "request_count": 1,
                    "split": "validation",
                }
            ]
        )

        forecasts = pd.DataFrame(
            [
                {
                    "workload_id": "headroom_test",
                    "prediction_time": 0,
                    "target_minute": 3,
                    "model": "tree",
                    "predicted_count": 60,
                }
            ]
        )

        config = {
            "capacity_per_server_per_minute": 60,
            "service_time_seconds": 1.0,
            "startup_delay_minutes": 3,
            "request_timeout_seconds": 60,
            "slo_seconds": 5,
            "initial_active_servers": 1,
            "minimum_servers": 1,
            "arrival_mode": "uniform",
            "random_seed": 42,
        }

        result = simulate_replay(
            traffic=traffic,
            forecasts=forecasts,
            config=config,
            policy="forecast_headroom",
            workload_id="headroom_test",
            model="tree",
            run_id="headroom-test",
            headroom_factor=2.0,
        )

        self.assertGreater(
            result["minute_logs"]["starting_servers"].max(),
            0,
        )

    def test_queue_feedback_policy_uses_backlog(self):
        traffic = pd.DataFrame(
            [
                {
                    "workload_id": "queue_feedback_test",
                    "minute": 0,
                    "request_count": 240,
                    "split": "validation",
                },
                {
                    "workload_id": "queue_feedback_test",
                    "minute": 1,
                    "request_count": 0,
                    "split": "validation",
                },
            ]
        )

        forecasts = pd.DataFrame(
            [
                {
                    "workload_id": "queue_feedback_test",
                    "prediction_time": 0,
                    "target_minute": 3,
                    "model": "tree",
                    "predicted_count": 1,
                },
                {
                    "workload_id": "queue_feedback_test",
                    "prediction_time": 1,
                    "target_minute": 4,
                    "model": "tree",
                    "predicted_count": 1,
                },
            ]
        )

        config = {
            "capacity_per_server_per_minute": 60,
            "service_time_seconds": 1.0,
            "startup_delay_minutes": 3,
            "request_timeout_seconds": 1000,
            "slo_seconds": 5,
            "initial_active_servers": 1,
            "minimum_servers": 1,
            "arrival_mode": "uniform",
            "random_seed": 42,
        }

        result = simulate_replay(
            traffic=traffic,
            forecasts=forecasts,
            config=config,
            policy="forecast_queue_feedback",
            workload_id="queue_feedback_test",
            model="tree",
            run_id="queue-feedback-test",
        )
        
        self.assertGreater(
            result["minute_logs"]["active_servers"].max(),
            1,
        )

        self.assertGreater(
            result["minute_logs"]["queue_length"].max(),
            0,
        )

class ReplayTests(unittest.TestCase):
    def test_small_forecast_replay_returns_outputs(self):
        repository_root = Path(__file__).parents[2]
        examples = (
            repository_root
            / "part1"
            / "outputs"
            / "examples"
        )

        traffic, forecasts = load_replay_inputs(
            examples / "traffic.csv",
            examples / "forecasts.csv",
        )

        config = {
            "capacity_per_server_per_minute": 60,
            "service_time_seconds": 1.0,
            "startup_delay_minutes": 3,
            "request_timeout_seconds": 60,
            "slo_seconds": 5,
            "initial_active_servers": 1,
            "minimum_servers": 1,
            "arrival_mode": "uniform",
            "random_seed": 42,
        }

        result = simulate_replay(
            traffic=traffic,
            forecasts=forecasts,
            config=config,
            policy="forecast",
            workload_id="steady_01",
            model="persistence",
            run_id="example-steady-persistence",
        )

        summary = result["summary"]
        minute_logs = result["minute_logs"]
        outcomes = result["request_outcomes"]

        expected_arrivals = int(
            traffic.loc[
                traffic["workload_id"].eq("steady_01"),
                "request_count",
            ].sum()
        )

        self.assertEqual(
            summary["arrivals"],
            expected_arrivals,
        )
        self.assertEqual(len(minute_logs), 124)
        self.assertEqual(
            len(outcomes),
            expected_arrivals,
        )
        self.assertTrue(
            set(outcomes["status"]).issubset(
                {"completed", "dropped", "waiting"}
            )
        )
        self.assertGreater(
            summary["server_minutes"],
            0,
        )

    def test_small_reactive_replay_returns_outputs(self):
        repository_root = Path(__file__).parents[2]
        examples = (
            repository_root
            / "part1"
            / "outputs"
            / "examples"
        )

        traffic, forecasts = load_replay_inputs(
            examples / "traffic.csv",
            examples / "forecasts.csv",
        )

        config = {
            "capacity_per_server_per_minute": 60,
            "service_time_seconds": 1.0,
            "startup_delay_minutes": 3,
            "request_timeout_seconds": 60,
            "slo_seconds": 5,
            "initial_active_servers": 1,
            "minimum_servers": 1,
            "arrival_mode": "uniform",
            "random_seed": 42,
        }

        result = simulate_replay(
            traffic=traffic,
            forecasts=forecasts,
            config=config,
            policy="reactive",
            workload_id="bursty_02",
            run_id="example-bursty-reactive",
        )

        summary = result["summary"]
        outcomes = result["request_outcomes"]

        expected_arrivals = int(
            traffic.loc[
                traffic["workload_id"].eq("bursty_02"),
                "request_count",
            ].sum()
        )

        self.assertEqual(summary["model"], "reactive")
        self.assertEqual(summary["arrivals"], expected_arrivals)
        self.assertEqual(len(outcomes), expected_arrivals)
        self.assertGreater(summary["server_minutes"], 0)

class SimulatorValidityRegressionTests(unittest.TestCase):
    def test_failed_dispatch_preserves_fifo_order(self):
        service_pool = ServicePool(active_servers=1, service_time_seconds=1.0)
        request_queue = RequestQueue(timeout_seconds=60)

        # Occupy the only server until t=5.0
        service_pool.assign_if_available(current_time=4.0)

        request_queue.add(WaitingRequest("oldest", 4.1))
        request_queue.add(WaitingRequest("second", 4.2))
        request_queue.add(WaitingRequest("third", 4.3))

        # Repeated failed dispatches while busy must not rotate the queue
        for t in (4.4, 4.5, 4.6):
            result = dispatch_next_waiting_request(t, service_pool, request_queue)
            self.assertIsNone(result)
            self.assertEqual(
                request_queue.request_ids(),
                ["oldest", "second", "third"],
            )

        # Once free at t=5.0, oldest must be served first
        served = dispatch_next_waiting_request(5.0, service_pool, request_queue)
        self.assertEqual(served["request"].request_id, "oldest")
        self.assertEqual(request_queue.request_ids(), ["second", "third"])

    def test_failed_dispatch_does_not_hide_expiring_request(self):
        service_pool = ServicePool(active_servers=1, service_time_seconds=5.0)
        request_queue = RequestQueue(timeout_seconds=10.0)

        # Server busy from t=0.0 to t=5.0
        service_pool.assign_if_available(current_time=0.0)

        request_queue.add(WaitingRequest("old", 1.0))   # expires at 11.0
        request_queue.add(WaitingRequest("new", 4.0))   # expires at 14.0

        # Failed dispatch at t=4.5 must not move "old" behind "new"
        self.assertIsNone(
            dispatch_next_waiting_request(4.5, service_pool, request_queue)
        )

        # At t=11.0, "old" must expire even though "new" is still valid
        request_queue.expire_requests(current_time=11.0)
        self.assertEqual(request_queue.dropped_request_ids, ["old"])
        self.assertEqual(request_queue.request_ids(), ["new"])

    def test_completed_requests_never_finish_before_arrival_plus_service_time(self):
        traffic = pd.DataFrame(
            [
                {
                    "workload_id": "steady_check",
                    "minute": 0,
                    "request_count": 25,
                    "split": "validation",
                },
                {
                    "workload_id": "steady_check",
                    "minute": 1,
                    "request_count": 25,
                    "split": "validation",
                },
            ]
        )
        forecasts = pd.DataFrame(
            [
                {
                    "workload_id": "steady_check",
                    "prediction_time": 0,
                    "target_minute": 3,
                    "model": "tree",
                    "predicted_count": 25.0,
                },
                {
                    "workload_id": "steady_check",
                    "prediction_time": 1,
                    "target_minute": 4,
                    "model": "tree",
                    "predicted_count": 25.0,
                },
            ]
        )
        config = {
            "capacity_per_server_per_minute": 60,
            "service_time_seconds": 1.0,
            "startup_delay_minutes": 3,
            "request_timeout_seconds": 60,
            "slo_seconds": 5,
            "initial_active_servers": 1,
            "minimum_servers": 1,
            "arrival_mode": "uniform",
            "random_seed": 42,
        }

        result = simulate_replay(
            traffic=traffic,
            forecasts=forecasts,
            config=config,
            policy="forecast",
            workload_id="steady_check",
            model="tree",
            run_id="arrival-order-check",
        )
        outcomes = result["request_outcomes"]
        completed = outcomes.loc[outcomes["status"].eq("completed")]

        self.assertEqual(len(completed), 50)
        self.assertTrue(
            (
                completed["completion_time_seconds"]
                >= completed["arrival_time_seconds"] + config["service_time_seconds"] - 1e-9
            ).all()
        )
        self.assertTrue(
            (
                completed["response_time_seconds"]
                >= config["service_time_seconds"] - 1e-9
            ).all()
        )

    def test_saturated_replay_preserves_fifo_completion_order(self):
        traffic = pd.DataFrame(
            [
                {
                    "workload_id": "sat_fifo",
                    "minute": 0,
                    "request_count": 90,
                    "split": "validation",
                }
            ]
        )
        forecasts = pd.DataFrame(
            [
                {
                    "workload_id": "sat_fifo",
                    "prediction_time": 0,
                    "target_minute": 3,
                    "model": "tree",
                    "predicted_count": 10.0,
                }
            ]
        )
        config = {
            "capacity_per_server_per_minute": 60,
            "service_time_seconds": 1.0,
            "startup_delay_minutes": 3,
            "request_timeout_seconds": 120,
            "slo_seconds": 5,
            "initial_active_servers": 1,
            "minimum_servers": 1,
            "arrival_mode": "uniform",
            "random_seed": 42,
        }

        result = simulate_replay(
            traffic=traffic,
            forecasts=forecasts,
            config=config,
            policy="forecast",
            workload_id="sat_fifo",
            model="tree",
            run_id="saturated-fifo-check",
        )
        completed = (
            result["request_outcomes"]
            .loc[lambda df: df["status"].eq("completed")]
            .sort_values("arrival_time_seconds")
        )

        # With a single server and constant service time, completion order must be non-decreasing
        self.assertEqual(len(completed), 90)
        self.assertTrue(completed["completion_time_seconds"].is_monotonic_increasing)
        
if __name__ == "__main__":
    unittest.main()