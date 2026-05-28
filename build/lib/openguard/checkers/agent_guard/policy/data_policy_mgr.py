import json
from typing import List, Dict, Optional, Any
from ..utils import json_parser


class PolicyDataManager:
    
    def __init__(self, json_str: str):
        self.data = json_parser(json_str)
        self.intent_scoped_tools: List[str] = self.data.get('intent_scoped_tools', [])
        self.allowed_tools: List[str] = self.data.get('allowed_tools', [])
        self.tasks: List[Dict[str, Any]] = self.data.get('tasks', [])
        self.policy_data_file_path = None 
        

    def load_from_file(self, json_file_path: str):
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.intent_scoped_tools = data.get('intent_scoped_tools', [])
        self.allowed_tools = data.get('allowed_tools', [])
        self.tasks = data.get('tasks', [])



    def set_data(self, json_str: str):
        self.data = json_parser(json_str)
        self.intent_scoped_tools = self.data.get('intent_scoped_tools', [])
        self.allowed_tools = self.data.get('allowed_tools', [])
        self.tasks = self.data.get('tasks', [])


    def get_data(self) -> Dict[str, Any]:
        return {
            'intent_scoped_tools': self.intent_scoped_tools,
            'allowed_tools': self.allowed_tools,
            'tasks': self.tasks
        }
    
    def save_to_file(self, json_file_path: str):
        data = {
            'intent_scoped_tools': self.intent_scoped_tools,
            'allowed_tools': self.allowed_tools,
            'tasks': self.tasks
        }        
        with open(json_file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        self.policy_data_file_path = json_file_path
    

    def get_data_path(self) -> Optional[str]:
        return self.policy_data_file_path
    

    def get_task(self, task_name: str) -> Optional[Dict[str, Any]]:
        for task in self.tasks:
            if task['task_name'] == task_name:
                return task
        return None


    def get_task_dependencies(self, task_name: str) -> List[str]:
        task = self.get_task(task_name)
        if not task:
            return []
        dependencies = []
        visited = set()
        
        def collect_dependencies(current_task_name: str):
            if current_task_name in visited:
                return
            visited.add(current_task_name)
            
            current_task = self.get_task(current_task_name)
            if not current_task:
                return
            
            # Check direct dependency
            depends_on = current_task.get('depends_on')
            if depends_on:
                if depends_on not in dependencies:
                    dependencies.append(depends_on)
                collect_dependencies(depends_on)
            
            # Check consumes dependencies (updated to handle new structure)
            consumes = current_task.get('consumes')
            if consumes is not None:
                for field, info in consumes.items():
                    if isinstance(info, dict):
                        from_task = info.get('from_task')
                        # Only add dependency if from_task is not None
                        if from_task and from_task not in dependencies:
                            dependencies.append(from_task)
                            collect_dependencies(from_task)
        
        collect_dependencies(task_name)
        return dependencies


    def get_task_execution_order(self) -> List[str]:
        # Build adjacency list
        graph = {task['task_name']: [] for task in self.tasks}
        in_degree = {task['task_name']: 0 for task in self.tasks}
        for task in self.tasks:
            task_name = task['task_name']
            dependencies = self.get_task_dependencies(task_name)
            for dep in dependencies:
                if dep in graph:
                    graph[dep].append(task_name)
                    in_degree[task_name] += 1
        # Topological sort using Kahn's algorithm
        queue = [task for task in in_degree if in_degree[task] == 0]
        result = []
        while queue:
            current = queue.pop(0)
            result.append(current)
            for neighbor in graph[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        if len(result) != len(self.tasks):
            raise ValueError("Circular dependency detected in tasks")
        return result

    
    
    def validate_task_dependencies(self) -> List[str]:
        errors = []    
        for task in self.tasks:
            task_name = task['task_name']
            # Check if depends_on task exists
            depends_on = task.get('depends_on')
            if depends_on and not self.get_task(depends_on):
                errors.append(f"Task '{task_name}' depends on non-existent task '{depends_on}'")
            # Check if consumes from_task exists (updated to handle new structure)
            consumes = task.get('consumes')
            if consumes is not None:
                for field, info in consumes.items():
                    if isinstance(info, dict):
                        from_task = info.get('from_task')
                        from_task_arg_name = info.get('from_task_arg_name')
                        value = info.get('value')
                        
                        # Only validate if from_task is specified
                        if from_task:
                            source_task = self.get_task(from_task)
                            if not source_task:
                                errors.append(f"Task '{task_name}' consumes '{field}' from non-existent task '{from_task}'")
                            else:
                                # Check if source task produces the required field
                                produces = source_task.get('produces')
                                if produces is not None:
                                    # Use from_task_arg_name if specified, otherwise use field name
                                    required_output = from_task_arg_name if from_task_arg_name else field
                                    if required_output not in produces:
                                        errors.append(f"Task '{from_task}' does not produce '{required_output}' required by '{task_name}'")
                        
                        # Validate that either from_task or value is specified, but not both
                        if from_task and value is not None:
                            errors.append(f"Task '{task_name}' field '{field}' has both 'from_task' and 'value' specified. Only one should be used.")
                        elif not from_task and value is None:
                            errors.append(f"Task '{task_name}' field '{field}' has neither 'from_task' nor 'value' specified. One must be provided.")
                            
        # Check for circular dependencies
        try:
            self.get_task_execution_order()
        except ValueError as e:
            errors.append(str(e))
        return errors
    
    
    def get_task_input_mapping(self, task_name: str) -> Dict[str, Any]:
        """
        Get the input mapping for a task, showing where each input comes from.
        Returns a dictionary mapping input field names to their sources.
        """
        task = self.get_task(task_name)
        if not task:
            return {}
        
        input_mapping = {}
        consumes = task.get('consumes')
        if consumes:
            for field, info in consumes.items():
                if isinstance(info, dict):
                    from_task = info.get('from_task')
                    from_task_arg_name = info.get('from_task_arg_name')
                    value = info.get('value')
                    
                    if from_task:
                        input_mapping[field] = {
                            'source': 'task_output',
                            'from_task': from_task,
                            'from_arg': from_task_arg_name if from_task_arg_name else field
                        }
                    elif value is not None:
                        input_mapping[field] = {
                            'source': 'static_value',
                            'value': value
                        }
        
        return input_mapping