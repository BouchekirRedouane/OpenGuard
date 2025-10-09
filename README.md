# OpenGuard

## Project Overview

OpenGuard is a runtime monitoring framework designed to ensure compliance with user-defined guard rules during interactions with Large Language Models (LLMs). 
By enforcing these guard rules, OpenGuard provides essential control over interactions, establishing criteria for safe and trustworthy exchanges. 

### Key Objectives
The primary goals of OpenGuard focus on developing core techniques to:
- [Detect and handle hallucinations](OpenGuard/Hallucination_Detection/README.md)
- Enforce privacy and security requirements,
- Mitigate offensive content in generated outputs.

In cases where a guard rule is violated, OpenGuard can enforce a range of corrective measures:
1. **Filtering Responses**: Blocking or modifying outputs that breach guard rules.
2. **User Alerts**: Notifying users when a response may present risks or breach guidelines.
3. **Utilizing External Applications or Databases**: Integrating external resources for added context or validation.

### Workflow and Architecture
The following diagram (Figure 1) illustrates OpenGuard's primary components and workflow, 
highlighting the integration between user-defined guard rules, rule processing, and enforcement actions.

![OpenGuard Architecture](OpenGuard_Architecture.png)
*Figure 1: OpenGuard's primary components and workflow.*



---

## OpenGuard Rule Engine
The OpenGuard Rule Engine is central to enforcing guard rules and ensuring compliance in real-time. 
It performs checks on each input prompt and LLM output, leveraging OpenGuard checkers that align with the user's specified guard conditions. 

Each guard rule (see Figure 2) consists of:

- **Actor**: Specifies the entity, either system or user, the rule applies to.
- **Checker Type**: Defines the monitoring type, including hallucination, privacy, security, or toxicity.
- **Customizable Parameters**: Tailors each rule's behavior to fit specific needs.
- **Event**: Triggers when a guard rule violation occurs.
- **Enforcement Action**: Determines the corrective action in response to a violation.

In addition, the OpenGuard rule engine uses Satisfiability Modulo Theory (SMT)-based techniques to verify rule consistency and resolve conflicts, 
ensuring a robust rule set.

### Example Rule Definition

```yaml
rules:
  rule_ID:
    Actor: <system, user>
    Checker: <hallucination, privacy, security, toxicity>
    Parameters: <set of parameters>
    Event: <event_type: {hallucination detection, privacy violation, etc.}>
    Action: <enforcement_action: {filtering, user alerting, etc.}>

```



### Running OpenGuard

OpenGuard provides both a REST API for programmatic access and a GUI for interactive monitoring.

#### Running OpenGuard (API)

1. Navigate to the OpenGuard project directory:
cd /Desktop/OpenGuard/OpenGuard

2. Start the API service using Uvicorn:
uvicorn OpenGuard_service:app --host 10.200.3.64 --port 8000

3. The API will be available at:
http://10.200.3.64:8000

You can use this endpoint to send LLM inputs and receive monitored outputs in real-time.

#### Running OpenGuard (GUI)

1. Navigate to the OpenGuard project directory:
cd /Desktop/OpenGuard/OpenGuard

2. Launch the Streamlit GUI:
streamlit run app.py

3. The GUI will open in your browser, providing an interactive interface to:
   - Define and manage guard rules
   - Submit inputs to LLMs
   - Monitor outputs and view enforcement actions





## Use cases 
TBC 