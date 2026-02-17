import os
from functools import lru_cache
from typing import Optional

try:
  from supabase import Client, create_client
except Exception:
  Client = object  # type: ignore[assignment]
  create_client = None


@lru_cache(maxsize=1)
def get_supabase_client() -> Optional[Client]:
  if create_client is None:
    return None
  url = os.getenv("SUPABASE_URL") or os.getenv("NEXT_PUBLIC_SUPABASE_URL")
  key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY")
  if not url or not key:
    return None
  return create_client(url, key)
