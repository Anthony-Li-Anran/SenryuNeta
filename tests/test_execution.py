import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from slm.cloud import estimate_training_seconds
from slm.execute import run
from slm.protocol import read_json, write_json


class ExecutionTests(unittest.TestCase):
    def test_time_estimate_uses_configured_batch_and_baseline(self):
        config = {'sequence_length': 100, 'accumulation_steps': 2, 'eval_steps': 3}
        # 1000 tokens -> 10 blocks -> 5 updates -> validations at 3 and 5,
        # plus a baseline validation before training.
        self.assertEqual(estimate_training_seconds(config, 1000, 100, 100, 50),
                         1.25 * (10 + 3 * 2))

    def test_training_failure_still_backs_up_run_and_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            data = Path(tmp) / 'data'
            data.mkdir()
            args = SimpleNamespace(output=str(output), data=str(data),
                                   backup=str(Path(tmp) / 'backup.tar.gz'))

            def fail_after_run_created(_):
                output.mkdir()
                write_json(output / 'failure.json', {'error': 'simulated'})
                raise RuntimeError('simulated training failure')

            with patch('slm.train.run', side_effect=fail_after_run_created), \
                    patch('slm.evaluate.run') as evaluate, \
                    patch('slm.backup.backup') as backup:
                with self.assertRaisesRegex(RuntimeError, 'simulated training failure'):
                    run(args)
                evaluate.assert_not_called()
                backup.assert_called_once_with(args.output, args.data, args.backup)

    def test_no_checkpoint_skips_final_test_and_records_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            args = SimpleNamespace(output=str(output), data=str(Path(tmp) / 'data'),
                                   backup=str(Path(tmp) / 'backup.tar.gz'))

            def end_without_checkpoint(_):
                output.mkdir()
                write_json(output / 'summary.json', {'status': 'not_passed'})

            with patch('slm.train.run', side_effect=end_without_checkpoint), \
                    patch('slm.evaluate.run') as evaluate, \
                    patch('slm.backup.backup') as backup:
                run(args)
                evaluate.assert_not_called()
                backup.assert_called_once()
            self.assertEqual(read_json(output / 'acceptance.json')['status'], 'not_passed')

    def test_backup_failure_keeps_training_error_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            args = SimpleNamespace(output=str(output), data=str(Path(tmp) / 'data'),
                                   backup=str(Path(tmp) / 'backup.tar.gz'))

            def fail_after_run_created(_):
                output.mkdir()
                raise RuntimeError('training failed')

            with patch('slm.train.run', side_effect=fail_after_run_created), \
                    patch('slm.backup.backup', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(RuntimeError, 'training failed'):
                    run(args)
            self.assertIn('disk full', read_json(output / 'backup_failure.json')['error'])


if __name__ == '__main__':
    unittest.main()
