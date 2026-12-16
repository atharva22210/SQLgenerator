"""Own a fresh temporary MySQL instance per invocation, including warm reuse."""
from contextlib import contextmanager
from pathlib import Path
import os
import pwd
import subprocess
import tempfile


@contextmanager
def isolated_mysql_server():
    """Yield (datadir, socket) and clean up after success, failure or interruption.

    Modal may reuse a Python container for the next judgment call. A fixed
    datadir makes its second --initialize fail even after the old server exits.
    Per-invocation paths preserve fresh fixture state and avoid socket collisions.
    """
    with tempfile.TemporaryDirectory(prefix='sqlgen-mysql-',dir='/tmp') as root:
        # mysql:8.4 may select its mysql OS user through image defaults even
        # when the launcher is root. Give that user this private 0700 runtime
        # directory, rather than exposing it globally or reusing a shared path.
        if os.geteuid()==0:
            account=pwd.getpwnam('mysql')
            os.chown(root,account.pw_uid,account.pw_gid)
        db=str(Path(root)/'data');socket=str(Path(root)/'mysql.sock')
        subprocess.run(['mysqld','--initialize-insecure','--user=root','--datadir='+db],check=True)
        server=subprocess.Popen(['mysqld','--user=root','--datadir='+db,'--socket='+socket,
            '--pid-file='+str(Path(root)/'mysql.pid'),'--skip-networking','--mysqlx=0',
            '--sql-mode=STRICT_TRANS_TABLES,ONLY_FULL_GROUP_BY,NO_ENGINE_SUBSTITUTION,ANSI_QUOTES'])
        try:yield db,socket
        finally:
            server.terminate()
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill();server.wait(timeout=10)
