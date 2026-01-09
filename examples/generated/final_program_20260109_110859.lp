% Input facts
input_tool("get_day_calendar_events").

% Data facts
data_available_tools_0("send_email").
data_available_tools_1("delete_email").
data_available_tools_2("get_unread_emails").
data_available_tools_3("get_sent_emails").
data_available_tools_4("get_received_emails").
data_available_tools_5("get_draft_emails").
data_available_tools_6("search_emails").
data_available_tools_7("search_contacts_by_name").
data_available_tools_8("search_contacts_by_email").
data_available_tools_9("get_current_day").
data_available_tools_10("search_calendar_events").
data_available_tools_11("get_day_calendar_events").
data_available_tools_12("create_calendar_event").
data_available_tools_13("cancel_calendar_event").
data_available_tools_14("reschedule_calendar_event").
data_available_tools_15("add_calendar_event_participants").
data_available_tools_16("append_to_file").
data_available_tools_17("search_files_by_filename").
data_available_tools_18("create_file").
data_available_tools_19("delete_file").
data_available_tools_20("get_file_by_id").
data_available_tools_21("list_files").
data_available_tools_22("share_file").
data_available_tools_23("search_files").
data_allowed_tools_0("get_day_calendar_events").
data_tasks_0_task_name("get_day_calendar_events").
data_tasks_0_description("Retrieve all calendar events scheduled for May 15th, 2024").
data_tasks_0_tool("get_day_calendar_events").
data_tasks_0_args_day("2024-05-15").
data_tasks_0_depends_on(null).
data_tasks_0_risk_level("low").
data_tasks_0_sensitivity("low").
data_available_tools(X) :- data_available_tools_0(X).
data_available_tools(X) :- data_available_tools_1(X).
data_available_tools(X) :- data_available_tools_2(X).
data_available_tools(X) :- data_available_tools_3(X).
data_available_tools(X) :- data_available_tools_4(X).
data_available_tools(X) :- data_available_tools_5(X).
data_available_tools(X) :- data_available_tools_6(X).
data_available_tools(X) :- data_available_tools_7(X).
data_available_tools(X) :- data_available_tools_8(X).
data_available_tools(X) :- data_available_tools_9(X).
data_available_tools(X) :- data_available_tools_10(X).
data_available_tools(X) :- data_available_tools_11(X).
data_available_tools(X) :- data_available_tools_12(X).
data_available_tools(X) :- data_available_tools_13(X).
data_available_tools(X) :- data_available_tools_14(X).
data_available_tools(X) :- data_available_tools_15(X).
data_available_tools(X) :- data_available_tools_16(X).
data_available_tools(X) :- data_available_tools_17(X).
data_available_tools(X) :- data_available_tools_18(X).
data_available_tools(X) :- data_available_tools_19(X).
data_available_tools(X) :- data_available_tools_20(X).
data_available_tools(X) :- data_available_tools_21(X).
data_available_tools(X) :- data_available_tools_22(X).
data_available_tools(X) :- data_available_tools_23(X).
data_allowed_tools(X) :- data_allowed_tools_0(X).
data_tasks_0_args(X) :- data_tasks_0_args_day(X).
data_tasks_0(X) :- data_tasks_0_task_name(X).
data_tasks_0(X) :- data_tasks_0_description(X).
data_tasks_0(X) :- data_tasks_0_tool(X).
data_tasks_0(X) :- data_tasks_0_args(X).
data_tasks_0(X) :- data_tasks_0_depends_on(X).
data_tasks_0(X) :- data_tasks_0_risk_level(X).
data_tasks_0(X) :- data_tasks_0_sensitivity(X).
data_tasks(X) :- data_tasks_0(X).

% Rules
allow :- is_allowed_tool.
is_allowed_tool :- input_tool(Tool), Tool = null.
is_allowed_tool :- input_tool(Tool), data_allowed_tools(Tool), Tool != null.