# Test Repository for Semantiscan

This is a small test repository used for end-to-end testing of semantiscan's ingestion and query pipelines.

## Contents

- **auth.py**: Authentication module with user login/logout functions
- **database.py**: Database connection and query utilities
- **config.yaml**: Configuration file for the application

## Authentication

The authentication module provides:
- User authentication with username/password
- Token-based session management
- Session lifecycle management

Example usage:
```python
from auth import AuthManager

manager = AuthManager()
token = manager.login("admin", "secret")
if token:
    print("Login successful!")
    manager.logout(token)
```

## Database

The database module provides:
- Database connection management
- Query execution utilities
- User CRUD operations

Example usage:
```python
from database import DatabaseConnection, get_user_by_id

conn = DatabaseConnection("localhost", 5432, "mydb")
conn.connect()
user = get_user_by_id(1)
print(f"User: {user['username']}")
conn.disconnect()
```

## Testing

This repository is designed to test:
1. Python file chunking with ANTLR strategy
2. YAML file chunking with format strategy
3. Markdown file chunking with agnostic strategy
4. Multi-file repository ingestion
5. Cross-file query retrieval
