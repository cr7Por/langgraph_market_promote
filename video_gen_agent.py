"""
A general agent for video generation.
"""

import json
import asyncio
import re
from typing import List, Dict, Any, Optional, TypedDict, AsyncGenerator
from dataclasses import dataclass
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from utils import init_model
from langgraph.prebuilt import ToolNode
from agent_tools import get_rag_data, search_web_using_bocha
from langchain_core.runnables import RunnableConfig
import subprocess
import tempfile
import requests
import os
import datetime
from typing import Annotated
from langgraph.graph import add_messages
from langchain_core.messages import RemoveMessage

@dataclass
class AdvertisementGenerationAgentInput:
    """Agent输入"""
    user_query: str
    dataset_id: str = ""

rag_tools = [get_rag_data, search_web_using_bocha] 

rag_tool_node = ToolNode(rag_tools)

@dataclass
class AdvertisementGenerationAgentOutput:
    """Agent生成结果"""
    user_query: str
    script: str
    image_desc: str
    result: str

    def to_dict(self):
        return {
            "user_query": self.user_query,
            "script": self.script,
            "image_desc": self.image_desc,
            "result": self.result
        }

@dataclass
class AdvertisementGenerationAgentConfig:
    """Agent配置"""
    agent_name: str
    scene_num: int

    def __init__(self, agent_name: str = "video_generation_agent", scene_num: int = 3):
        self.agent_name = agent_name
        self.scene_num = scene_num

class AdvertisementGenerationAgentState(TypedDict):
    """LangGraph Agent状态"""
    # 基本信息
    #user_query: str = ""
    dataset_id: str = ""
    scripts: list[str] = []
    image_desc: str = ""
    scene_count: int = 0
    scene_video_urls: list[str] = []
    video_prompt: str = ""
    result: str = ""
    oss_url: str = ""
    messages: Annotated[list, add_messages]
    

class AdvertisementGenerationAgent:
    """基于LangGraph的视频生成Agent"""
    
    def __init__(self, config: AdvertisementGenerationAgentConfig):
        self.config = config
        self.app = self._build_graph()
        self.model_plus, self.model_turbo = init_model()
        self.model_script = self.model_plus.bind_tools(rag_tools)
        self.model_videogen = self.model_turbo.bind_tools(video_tools)

    
    # Define the function that determines whether to continue or not
    async def should_script_continue(self, state: AdvertisementGenerationAgentState) -> str:
        messages = state["messages"]
        # Check if last message has tool_calls
        last_msg = messages[-1] if messages else None
        if last_msg and hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            return 'tools'

        return 'completed'
    # Define the function that determines whether to continue or not
    async def should_video_continue(self, state: AdvertisementGenerationAgentState) -> str:
        messages = state["messages"]
        # Check if last message has tool_calls
        last_msg = messages[-1] if messages else None
        if last_msg and hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            return 'tools'

        scripts = state.get("scripts", [])
        scene_count = state.get("scene_count", 0)
        if scene_count >= len(scripts):
            print(f'all {scene_count} scene completed')
            return 'all_scene_completed'

        print(f'{scene_count} scene completed')
        return 'one_scene_completed'

    def _build_graph(self) -> StateGraph:
        """构建LangGraph状态图"""
        workflow = StateGraph(AdvertisementGenerationAgentState)
        workflow.add_node('video_tools', video_tool_node)
        workflow.add_node('rag_tools', rag_tool_node)
        workflow.add_node("script_generation", self._script_generation)
        workflow.add_node("parse_script", self._parse_script)
        workflow.add_node("prompt_generation", self._video_prompt_generation)
        workflow.add_node("video_generation", self._video_generation)
        workflow.add_node('ffmpeg_combine', self._ffmpeg_combine)
        workflow.add_node('upload_video', self._upload_oss)
        
        workflow.set_entry_point("script_generation")
        workflow.add_conditional_edges("script_generation",
            self.should_script_continue,
            {
                "tools": "rag_tools",
                "completed": "parse_script"
            })
        workflow.add_edge('parse_script', 'prompt_generation')
        workflow.add_edge('prompt_generation', 'video_generation')
        workflow.add_conditional_edges("video_generation", self.should_video_continue, 
        {'tools': 'video_tools', 'one_scene_completed': 'prompt_generation', 'all_scene_completed': 'ffmpeg_combine'})
        workflow.add_edge("rag_tools", "script_generation")
        workflow.add_edge("video_tools", "video_generation")
        workflow.add_edge("ffmpeg_combine", 'upload_video')
        workflow.add_edge("upload_video", END)
        return workflow.compile()
    
    async def _script_generation(self, state: AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
        """FFmpeg combine"""
        dataset_id = state.get('dataset_id', '')
        system_message = SystemMessage(
            content=f"""You are a video script generation expert, you should generate scene script according to user's demand,
            according to the user input, first you should call rag tool, 
            try to find information related to what user want to generate,
            the dataset_id to search the RAG database is {dataset_id},
            then you generate the script for each scene, you need write script for {self.config.scene_num} scenes, 
            each scene is a 5 seconds video, so the script should be a 5 seconds video script, don't push too much thing in one scene,
            a scene should consist subject, environment, the action of the subject and the change of the environment,
            the subject should be the main character of the video, the environment should be the background of the video,
            the script should be in the format of:
            scene_number: script
            scene_number: script
            ...
            scene_number: script
            """
        )

        #user_messages=[HumanMessage(content=f"user input are : {state['user_query']}")]
        message_updates = await self.model_script.ainvoke([system_message] + state['messages'])
        #print('script_generation llm response', message_updates)
        
        return {'messages': message_updates} 

    async def _parse_script(self, state: AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
        raw_script_text = []
        last_message = state.get('messages', [])[-1]
        content = last_message.content.strip()
        if content:
            raw_script_text.append(content)

        combined_script = "\n".join(raw_script_text)
        parsed_scripts: List[str] = []
        for line in combined_script.splitlines():
            if not line.strip():
                continue
            if ":" in line:
                _, script_text = line.split(":", 1)
                parsed_scripts.append(script_text.strip())
            else:
                parsed_scripts.append(line.strip())

        if not parsed_scripts:
            raise ValueError("未能从模型返回中解析到任何场景脚本")

        if len(parsed_scripts) < self.config.scene_num:
            print(f"[script_generation] Warning: 仅解析到 {len(parsed_scripts)} 个场景脚本，少于配置的 {self.config.scene_num} 个，将重复最后一个脚本补足。")
            last_script = parsed_scripts[-1]
            while len(parsed_scripts) < self.config.scene_num:
                parsed_scripts.append(last_script)

        print('generate scripts: ', parsed_scripts)
        return {'scripts': parsed_scripts[:self.config.scene_num], 'scene_count': 0}
    

    async def run_with_monitoring_events(
        self,
        input: AdvertisementGenerationAgentInput,
        config: Optional[RunnableConfig] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """使用事件流监控运行Agent，返回事件流"""
        initial_state = AdvertisementGenerationAgentState(
            user_query=input.user_query,
            dataset_id=input.dataset_id,
            scripts=[],
            image_desc="",
            scene_count=0,
            scene_video_urls=[],
            result="",
            messages=[HumanMessage(content=input.user_query)],
            video_prompt="",
        )
        print(f"🚀 video generation agent Starting - {input.user_query}")
        cfg = config or RunnableConfig(configurable={"scene_num": self.config.scene_num})
        async for event in self.app.astream_events(initial_state, config=cfg, version="v2"):
            #print(f"video generation event: {event}")
            yield event
        

async def _run_agent(agent: AdvertisementGenerationAgent, agent_input: AdvertisementGenerationAgentInput) -> AdvertisementGenerationAgentOutput:
    """Helper coroutine to consume agent event stream and build output."""
    def _serialize(obj: Any) -> Any:
        if hasattr(obj, "to_json"):
            return obj.to_json()
        if isinstance(obj, (HumanMessage, SystemMessage, AIMessage, ToolMessage)):
            return {
                "type": obj.__class__.__name__,
                "content": obj.content,
                "additional_kwargs": getattr(obj, "additional_kwargs", {}),
            }
        if isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_serialize(item) for item in obj]
        return obj

    result_messages: list[Dict[str, Any]] = []
    async for event in agent.run_with_monitoring_events(agent_input):
        result_messages.append(event)

    # For demo purposes, store raw events as JSON string in result field
    result_json = json.dumps(_serialize(result_messages), ensure_ascii=False, indent=2)
    return AdvertisementGenerationAgentOutput(
        user_query=agent_input.user_query,
        script="",
        image_desc="",
        result=result_json,
    )


if __name__ == "__main__":
    # init instance
    config = AdvertisementGenerationAgentConfig(
        agent_name="video_generation_agent_vtes11",
        scene_num=2
    )
    agent = AdvertisementGenerationAgent(config)

    user_query = "请生成一个关于女人通过医美变得光彩照人的视频"
    agent_input = AdvertisementGenerationAgentInput(user_query=user_query, dataset_id='4b8c848eb31011f08b4c22715a4cef8f')
    agent_output = asyncio.run(_run_agent(agent, agent_input))
    print(agent_output.to_dict())
