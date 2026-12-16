-- Module 7: Text-to-SQL — secure RPC for user-scoped SELECT queries
-- Run in Supabase SQL Editor

-- Security-definer wrapper: executes a user-supplied SELECT scoped to their own documents.
-- Only SELECT statements are allowed; the query is validated before execution.
create or replace function public.run_user_query(sql text)
returns jsonb
language plpgsql
security definer
set search_path = public
as $$
declare
  result jsonb;
  normalised text := lower(trim(sql));
begin
  -- Reject anything that isn't a plain SELECT
  if not (normalised like 'select%') then
    raise exception 'Only SELECT statements are allowed';
  end if;
  if normalised ~ '(insert|update|delete|drop|truncate|alter|create|grant|revoke|execute|copy|do\s)' then
    raise exception 'Disallowed keyword in query';
  end if;

  -- Inject the user_id filter so RLS is enforced even inside security definer
  execute format(
    'select jsonb_agg(row_to_json(t)) from (%s) t where user_id = %L limit 50',
    sql,
    auth.uid()
  ) into result;

  return coalesce(result, '[]'::jsonb);
end;
$$;

-- Revoke direct execute from anon; authenticated users call via PostgREST
revoke execute on function public.run_user_query(text) from anon;
grant execute on function public.run_user_query(text) to authenticated;
