import sqlite3

class SQLiteExecutor:
    def __init__(self, db_path):
        self.db_path = db_path

    def execute(self, query, params=None, max_rows=100):
        result = {
            'success': True,
            'columns': [],
            'rows': [],
            'error': ""
        }
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(query, params or ())
                # Fetch columns and up to max_rows rows for preview
                result['columns'] = [col[0] for col in cursor.description] if cursor.description else []
                result['rows'] = cursor.fetchmany(max_rows)
        except Exception as e:
            result['success'] = False
            result['error'] = str(e)
        return result

    def pragma_tables(self):
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            return []
