import os

import pytest
from airflow.models import DagBag

DAG_ID = "sales_forecast_training"


class TestDagIntegrity:
    @pytest.fixture(scope="class")
    def dagbag(self):
        """Create a DagBag from the project's dags/ folder"""
        dag_folder = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "dags"
        )
        return DagBag(dag_folder=dag_folder, include_examples=False)

    def test_no_import_errors(self, dagbag):
        """All DAG files import without errors"""
        assert dagbag.import_errors == {}, f"DAG import errors: {dagbag.import_errors}"

    def test_dag_loaded(self, dagbag):
        """The training DAG is present"""
        assert DAG_ID in dagbag.dags, f"DAG {DAG_ID} not found in DagBag"

    def test_dag_structure(self, dagbag):
        """Training DAG has the expected tasks and ordering"""
        dag = dagbag.get_dag(DAG_ID)
        task_ids = {task.task_id for task in dag.tasks}
        expected_tasks = {
            "extract_data_task",
            "validate_data_task",
            "train_models_task",
            "evaluate_models_task",
            "register_best_model_task",
            "transition_to_production_task",
            "generate_performance_report_task",
            "cleanup",
        }
        missing = expected_tasks - task_ids
        assert not missing, f"Missing tasks in {DAG_ID}: {missing}"

        def downstream(task_id):
            return {t.task_id for t in dag.get_task(task_id).downstream_list}

        assert "validate_data_task" in downstream("extract_data_task")
        assert "train_models_task" in downstream("validate_data_task")
        assert "evaluate_models_task" in downstream("train_models_task")
        assert "register_best_model_task" in downstream("evaluate_models_task")
        assert "transition_to_production_task" in downstream("register_best_model_task")
        assert "cleanup" in downstream("train_models_task")
        # cleanup always runs, so nothing that can fail may be hidden behind it
        assert dag.get_task("cleanup").trigger_rule == "all_done"
        assert not downstream("transition_to_production_task")
        assert not downstream("generate_performance_report_task")

    def test_dag_schedule(self, dagbag):
        """Training runs weekly (Airflow 3 removed schedule_interval; use the timetable)"""
        dag = dagbag.get_dag(DAG_ID)
        assert dag.timetable.summary in ("@weekly", "0 0 * * 0")  # the same schedule, written two ways

    def test_dag_tags(self, dagbag):
        """DAGs are tagged with 'ml'"""
        for dag_id, dag in dagbag.dags.items():
            assert "ml" in dag.tags, f"DAG {dag_id} should have 'ml' tag"

    def test_dag_retries(self, dagbag):
        """All DAGs have retries configured"""
        for dag_id, dag in dagbag.dags.items():
            assert dag.default_args.get("retries", 0) >= 2, \
                f"DAG {dag_id} should have at least 2 retries configured"
