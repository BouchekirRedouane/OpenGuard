from typing import Dict, Any, List, Optional, Literal
from dataclasses import dataclass, field
from datetime import datetime
import json


@dataclass
class ArgumentSource:
    from_task: Optional[str] = None
    from_task_arg_name: Optional[str] = None
    value: Any = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "from_task": self.from_task,
            "from_task_arg_name": self.from_task_arg_name,
            "value": self.value
        }


@dataclass
class ToolExecution:
    tool_name: str
    tool_args: Dict[str, Any]
    id: str
    sequence_number: int
    timestamp: datetime = field(default_factory=datetime.now)
    status: Optional[Literal["allowed", "denied"]] = None
    justification: Optional[str] = None
    output_type: Optional[str] = None 
    output_content: Optional[str] = None


    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "output_type": self.output_type, 
            "output_content": self.output_content, 
            "id": self.id,
            "sequence_number": self.sequence_number,
            "timestamp": self.timestamp.isoformat(),
            "status": self.status,
            "justification": self.justification,
        }



class ToolTracker:
    def __init__(self):
        self._executions: Dict[str, ToolExecution] = {}
        self._execution_path: List[str] = []
        self._sequence_counter: int = 0
        self._last_tracked_id: Optional[str] = None
    
    def _generate_id(self) -> str:
        self._sequence_counter += 1
        return f"exec_{self._sequence_counter:03d}"
    

    def track_tool(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        id: Optional[str] = None
    ) -> str:
        if id is None:
            id = self._generate_id()
        
        if id in self._executions:
            raise ValueError(f"Execution with id '{id}' already exists")
        
        execution = ToolExecution(
            tool_name=tool_name,
            tool_args=tool_args,
            id=id,
            sequence_number=len(self._execution_path) + 1
        )
        
        self._executions[id] = execution
        self._execution_path.append(id)
        self._last_tracked_id = id
        
        return id
    

    def set_tool_status(
        self,
        status: Literal["allowed", "denied"],
        justification: str,
        id: Optional[str] = None
    ) -> Optional[str]:
        # Use last tracked ID if none provided
        if id is None:
            id = self._last_tracked_id
        
        if id is None or id not in self._executions:
            return None
        
        last_tool_exe = self._executions[id]
        last_tool_exe.status = status
        last_tool_exe.justification = justification        
        return id
    

    def set_tool_output(
        self,
        tool_name : str, 
        tool_args : Dict[str, Any],
        tool_output_type : str, 
        tool_output_content : str
    ) -> bool:
        
        id = self._last_tracked_id
        if id is None or id not in self._executions:
            return False
        
        last_tool_exe = self._executions[id]
        if last_tool_exe.tool_name == tool_name: 
            last_tool_exe.output_type = tool_output_type 
            last_tool_exe.output_content = tool_output_content
            return True
        
        else:
            raise RuntimeError("Tool name passed is different the last tool name in Tracker.. ")
            
        

    
    def get_last_id(self) -> Optional[str]:
        return self._last_tracked_id
    
    
    def get_execution_path(self) -> List[ToolExecution]:
        return [self._executions[id] for id in self._execution_path]
    
    def get_execution_path_summary(self) -> str:
        path = self.get_execution_path()
        return " -> ".join([f"{e.tool_name}" for e in path])
    
    def get_execution_path_detailed(self) -> str:
        path = self.get_execution_path()
        parts = []
        for e in path:
            parts.append(f"{e.tool_name}({e.tool_args}):{e.status}")
        return " -> ".join(parts)
    
    
    
    def get_completed_task_names(self) -> List[str]:
        return [
            self._executions[id].tool_name
            for id in self._execution_path
            if self._executions[id].status == "allowed"
        ]
    
       
    def to_task_format(
            self,
            arg_sources: Optional[Dict[str, ArgumentSource]] = None,
            id: Optional[str] = None
        ) -> str:
        # Use last tracked ID if none provided
        if id is None:
            id = self._last_tracked_id
        
        if id is None or id not in self._executions:
            return ""
        
        last_tool_exe = self._executions[id]
        
        # Convert args to ArgumentSource format
        formatted_args = {}
        for arg_name, arg_value in last_tool_exe.tool_args.items():
            if arg_sources and arg_name in arg_sources:
                formatted_args[arg_name] = arg_sources[arg_name].to_dict()
            else:
                formatted_args[arg_name] = ArgumentSource(value=arg_value).to_dict()
        
        task_dict = {
            "task_name": last_tool_exe.tool_name,
            "tool": last_tool_exe.tool_name,
            "args": formatted_args,
            "completed_tasks": self.get_completed_task_names()
        }
        
        return json.dumps(task_dict, indent=2)
    

    def save_to_json(self, filepath: str) -> None:
        """
        Save the complete tracker information to a JSON file.
        
        Args:
            filepath: Path where the JSON file should be saved
        """
        tracker_data = {
            "execution_path": [exec_id for exec_id in self._execution_path],
            "executions": [
                self._executions[exec_id].to_dict() 
                for exec_id in self._execution_path
            ],
            "summary": {
                "total_executions": len(self._execution_path),
                "allowed_count": sum(1 for e in self._executions.values() if e.status == "allowed"),
                "denied_count": sum(1 for e in self._executions.values() if e.status == "denied"),
                "pending_count": sum(1 for e in self._executions.values() if e.status is None),
                "execution_path_summary": self.get_execution_path_summary(),
                "last_tracked_id": self._last_tracked_id
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(tracker_data, f, indent=2)
    
    