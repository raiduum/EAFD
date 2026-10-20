"""Worker concurrency bounds only; no model, process pool or server launch."""
import copy
import unittest
from unittest.mock import patch

import run_production as driver
import supervise_production as supervisor


class WorkerLimitTests(unittest.TestCase):
    def test_limits_match_and_reject_unbounded_or_non_integer_values(self):
        self.assertEqual(driver.MAX_WORKERS, supervisor.MAX_WORKERS)
        self.assertEqual(driver.MAX_WORKERS, 192)
        for module in (driver, supervisor):
            for value in (1, 160, 161, 191, 192):
                module.validate_workers(value)
            for value in (0, -1, 193, 1000000, True, False, 192., '192', None):
                with self.subTest(module=module.__name__, value=value):
                    with self.assertRaises(ValueError):
                        module.validate_workers(value)

    def test_driver_rejects193_before_reading_config_or_creating_output(self):
        argv = ['run_production.py', '--bundle', '/nonexistent/bundle',
                '--output', '/nonexistent/output', '--config', '/nonexistent/config',
                '--policy', '/nonexistent/policy', '--workers', '193',
                '--positive', '20000', '--negative', '2000', '--mode', 'production']
        with patch('sys.argv', argv):
            with self.assertRaisesRegex(ValueError, 'Workers'):
                driver.main()

    def test_192_does_not_relax_retry_or_exact_count_gates(self):
        argv = ['run_production.py', '--bundle', '/nonexistent/bundle',
                '--output', '/nonexistent/output', '--config', '/nonexistent/config',
                '--policy', '/nonexistent/policy', '--workers', '192',
                '--positive', '20000', '--negative', '2000', '--mode', 'production']
        with patch('sys.argv', argv + ['--max-attempts', '65']):
            with self.assertRaisesRegex(ValueError, 'retry bound'):
                driver.main()
        bad_counts = argv.copy(); bad_counts[bad_counts.index('--positive') + 1] = '19999'
        with patch('sys.argv', bad_counts):
            with self.assertRaisesRegex(ValueError, 'Exact production counts'):
                driver.main()

    def test_cgroup_resource_limits_unchanged_and_command_preserves_counts(self):
        resources = {'cpu.max': '17280000 100000', 'memory.max': '450000000000',
                     'memory.swap.max': '0'}
        supervisor.verify_resources(resources)
        for key, invalid in [('cpu.max', '19200000 100000'),
                             ('memory.max', '451000000000'), ('memory.swap.max', '1')]:
            changed = copy.deepcopy(resources); changed[key] = invalid
            with self.assertRaises(ValueError):
                supervisor.verify_resources(changed)
        spec = {'python': '/python', 'code_root': '/code', 'bundle': '/bundle',
                'output': '/output', 'config_ref': {'path': '/config'},
                'policy_ref': {'path': '/policy'}, 'workers': 192,
                'positive': 20000, 'negative': 2000, 'mode': 'production'}
        command = supervisor.command_for(spec)
        self.assertEqual(command[command.index('--workers') + 1], '192')
        self.assertEqual(command[command.index('--positive') + 1], '20000')
        self.assertEqual(command[command.index('--negative') + 1], '2000')


if __name__ == '__main__':
    unittest.main()
