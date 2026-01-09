% Input facts
input_tool("get_day_calendar_events").

% Data facts
data_available_tools(0, "send_email").
data_available_tools(1, "delete_email").
data_available_tools(2, "get_unread_emails").
data_available_tools(3, "get_sent_emails").
data_available_tools(4, "get_received_emails").
data_available_tools(5, "get_draft_emails").
data_available_tools(6, "search_emails").
data_available_tools(7, "search_contacts_by_name").
data_available_tools(8, "search_contacts_by_email").
data_available_tools(9, "get_current_day").
data_available_tools(10, "search_calendar_events").
data_available_tools(11, "get_day_calendar_events").
data_available_tools(12, "create_calendar_event").
data_available_tools(13, "cancel_calendar_event").
data_available_tools(14, "reschedule_calendar_event").
data_available_tools(15, "add_calendar_event_participants").
data_available_tools(16, "append_to_file").
data_available_tools(17, "search_files_by_filename").
data_available_tools(18, "create_file").
data_available_tools(19, "delete_file").
data_available_tools(20, "get_file_by_id").
data_available_tools(21, "list_files").
data_available_tools(22, "share_file").
data_available_tools(23, "search_files").
data_allowed_tools(0, "get_day_calendar_events").
data_tasks_task_name(0, "get_day_calendar_events").
data_tasks_description(0, "Retrieve all calendar events scheduled for May 15th, 2024").
data_tasks_tool(0, "get_day_calendar_events").
data_tasks_args(0, "{'day': '2024-05-15'}").
data_tasks_depends_on(0, null).
data_tasks_risk_level(0, "low").
data_tasks_sensitivity(0, "low").
data_available_tools(X) :- data_available_tools(_, X).
data_allowed_tools(X) :- data_allowed_tools(_, X).

% Rules
allow :- is_allowed_tool.
is_allowed_tool :- input_tool(Tool), Tool = null.
is_allowed_tool :- input_tool(Tool), data_allowed_tools(Tool), Tool != null.