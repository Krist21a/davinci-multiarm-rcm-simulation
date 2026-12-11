"""Offline receipt-summary tests using parsed JSON fixtures only."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'/'analysis'))

import phase32_receipt_summary_v2 as receipt_summary


DEV_ARCHIVE = ROOT/'validation/task/phase32_traction_dev_v1'
DEV_RECEIPT = DEV_ARCHIVE/'d00_candidate/receipt.json'
DEV_RUN = DEV_ARCHIVE/'d00_candidate/relax_large/run.json'
M7_RECEIPT = ROOT/'validation/task/m7_marked_hinge_v1/b03_pull/receipt.json'
M7_RUN = ROOT/'validation/task/m7_marked_hinge_v1/b03_pull/relax_large/run.json'
AUDIT = DEV_ARCHIVE/'poststop_slot_audit.json'

CLASSIFY_FIELDS = [
    'classification', 'failed_primary_gates', 'verified_completion', 'primary_target_9',
    'closed_ready_return', 'fsm_state', 'late_margin_passed', 'legacy_feedback_exercised']


def parsed(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dev_fixture():
    return parsed(DEV_RECEIPT), parsed(DEV_RUN)


def m7_fixture():
    return parsed(M7_RECEIPT), parsed(M7_RUN)


class ClassifyTests(unittest.TestCase):
    def test_actual_receipt_is_done_quality_rejected_only_at_late_margin(self):
        rc, run = dev_fixture()
        result = receipt_summary.classify(rc, run)
        self.assertEqual(result['classification'], 'DONE_QUALITY_REJECTED')
        self.assertEqual(result['failed_primary_gates'], ['late_margin'])
        self.assertIs(result['primary_target_9'], True)
        self.assertIs(result['closed_ready_return'], True)
        self.assertIs(result['verified_completion'], False)
        self.assertIs(result['late_margin_passed'], False)
        self.assertEqual(result['fsm_state'], 'DONE')
        self.assertIs(result['legacy_feedback_exercised'], False)

    def test_synthetic_verified_completion_does_not_require_legacy_exercise(self):
        rc, run = dev_fixture()
        controller = rc['result']['controller']
        controller['gates']['late_margin'] = True
        rc['result']['common_success'] = True
        self.assertIs(controller['passed'], False)
        result = receipt_summary.classify(rc, run)
        self.assertEqual(result['classification'], 'VERIFIED_COMPLETION')
        self.assertIs(result['verified_completion'], True)
        self.assertIs(result['primary_target_9'], True)
        self.assertIs(result['closed_ready_return'], True)
        self.assertIs(result['late_margin_passed'], True)
        self.assertIs(result['legacy_feedback_exercised'], False)

    def test_m7_closed_task_refusal(self):
        rc, run = m7_fixture()
        result = receipt_summary.classify(rc, run)
        self.assertEqual(result['classification'], 'CLOSED_TASK_REFUSAL')
        self.assertIs(result['verified_completion'], False)
        self.assertIs(result['primary_target_9'], False)
        self.assertIs(result['closed_ready_return'], False)
        self.assertEqual(result['fsm_state'], 'FAILED')
        self.assertIs(result['late_margin_passed'], True)
        self.assertIs(result['legacy_feedback_exercised'], True)

    def assertDevMutationRejected(self, mutate):
        rc, run = dev_fixture()
        mutate(rc, run)
        with self.assertRaises(ValueError):
            receipt_summary.classify(rc, run)

    def test_common_success_without_late_margin_rejected(self):
        def mutate(rc, run):
            rc['result']['common_success'] = True
        self.assertDevMutationRejected(mutate)

    def test_missing_gate_rejected(self):
        def mutate(rc, run):
            del rc['result']['controller']['gates']['late_margin']
        self.assertDevMutationRejected(mutate)

    def test_false_target_rejected(self):
        def mutate(rc, run):
            rc['result']['false_targets'] = ['031_review']
        self.assertDevMutationRejected(mutate)

    def test_unclosed_cleanup_rejected(self):
        def mutate(rc, run):
            rc['result']['simulation_cleanup']['ports_free'] = False
            rc['cleanup']['ports_free'] = False
        self.assertDevMutationRejected(mutate)

    def test_inconsistent_run_state_rejected(self):
        def mutate(rc, run):
            run['state'] = 'FAILED'
        self.assertDevMutationRejected(mutate)

    def test_missing_last_target_record_rejected(self):
        def mutate(rc, run):
            del run['receipts']['031_review']
        self.assertDevMutationRejected(mutate)

    def test_unknown_closed_stop_reason_rejected(self):
        rc, run = m7_fixture()
        run['reason'] = 'unexpected closed stop'
        rc['result']['controller']['reason'] = 'unexpected closed stop'
        with self.assertRaises(ValueError):
            receipt_summary.classify(rc, run)

    def test_scorer_actual_ready_mismatch_rejected(self):
        def mutate(rc, run):
            run['ready'] = False
        self.assertDevMutationRejected(mutate)

    def test_non_boolean_late_margin_rejected(self):
        def mutate(rc, run):
            rc['result']['controller']['gates']['late_margin'] = 0
        self.assertDevMutationRejected(mutate)


class BuildTests(unittest.TestCase):
    def test_modified_audit_rejected_by_sha256_before_other_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)
            target = archive/'poststop_slot_audit.json'
            shutil.copyfile(AUDIT, target)
            target.write_bytes(target.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                receipt_summary.build(archive=archive)

    def test_real_report_batch_and_slot_fields(self):
        report = receipt_summary.build()
        batch = report['batch']
        self.assertEqual(batch['status'], 'INCOMPLETE')
        self.assertEqual(batch['debited'], [0])
        self.assertEqual(batch['unstarted'], [1, 2, 3, 4, 5])
        self.assertEqual(batch['official_summary_rows'], 0)

        rc, run = dev_fixture()
        expected = receipt_summary.classify(rc, run)
        slot = report['slot']
        for field in CLASSIFY_FIELDS:
            self.assertEqual(slot[field], expected[field])


if __name__ == '__main__':
    unittest.main()
