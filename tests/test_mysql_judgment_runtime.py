"""Regression: sequential scoring in a warm worker must never reuse a datadir."""
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock,patch
from SFT.sequential_behavioral_forgetting.mysql_runtime import isolated_mysql_server


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        # Lifecycle tests do not assume the test runner has a mysql OS account.
        patcher=patch('SFT.sequential_behavioral_forgetting.mysql_runtime.os.geteuid',return_value=1000)
        patcher.start();self.addCleanup(patcher.stop)

    def test_root_runtime_directory_is_owned_by_mysql_os_user(self):
        account=Mock(pw_uid=999,pw_gid=999)
        with patch('SFT.sequential_behavioral_forgetting.mysql_runtime.os.geteuid',return_value=0),patch('SFT.sequential_behavioral_forgetting.mysql_runtime.pwd.getpwnam',return_value=account),patch('SFT.sequential_behavioral_forgetting.mysql_runtime.os.chown') as owner,patch('SFT.sequential_behavioral_forgetting.mysql_runtime.subprocess.run'),patch('SFT.sequential_behavioral_forgetting.mysql_runtime.subprocess.Popen',return_value=Mock()):
            with isolated_mysql_server() as (db,_):
                owner.assert_called_once_with(str(Path(db).parent),999,999)
    def test_two_warm_calls_have_fresh_storage_and_cleanup_on_failure(self):
        servers=[];paths=[]
        def initialize(args,check):
            db=Path(next(x.split('=',1)[1] for x in args if x.startswith('--datadir=')))
            self.assertFalse(db.exists());db.mkdir();(db/'fixture').write_text('old state')
        def start(args):
            server=Mock();servers.append(server);return server
        with patch('SFT.sequential_behavioral_forgetting.mysql_runtime.subprocess.run',side_effect=initialize),patch('SFT.sequential_behavioral_forgetting.mysql_runtime.subprocess.Popen',side_effect=start):
            with isolated_mysql_server() as (db,socket):paths.append(db);self.assertTrue(Path(db).exists())
            with self.assertRaisesRegex(ValueError,'failed judgment'):
                with isolated_mysql_server() as (db,socket):paths.append(db);raise ValueError('failed judgment')
        self.assertNotEqual(*paths)
        self.assertTrue(all(not Path(p).exists() for p in paths))
        for server in servers:server.terminate.assert_called_once();server.wait.assert_called_once_with(timeout=30)

    def test_stuck_server_is_killed_before_storage_cleanup(self):
        server=Mock();server.wait.side_effect=[subprocess.TimeoutExpired('mysqld',30),0]
        with patch('SFT.sequential_behavioral_forgetting.mysql_runtime.subprocess.run'),patch('SFT.sequential_behavioral_forgetting.mysql_runtime.subprocess.Popen',return_value=server):
            with isolated_mysql_server() as (db,_):root=Path(db).parent
        server.kill.assert_called_once();self.assertFalse(root.exists())
