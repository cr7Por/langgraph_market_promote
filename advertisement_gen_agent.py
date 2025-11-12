"""
A general agent for video generation.
"""

from itertools import product
import json
import asyncio
import re
from typing import List, Dict, Any, Optional, TypedDict, AsyncGenerator
from dataclasses import dataclass
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END, START
from utils import init_model
from langgraph.prebuilt import ToolNode
from agent_tools import get_rag_data, search_web_using_bocha
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from typing import Annotated
from langgraph.graph import add_messages
from langchain_core.messages import RemoveMessage
from prompts import sumamry_prompt, research_agent_prompt, instagram_prompt, twitter_prompt

@dataclass
class AdvertisementGenerationAgentInput:
    """Agent输入"""
    user_query: str
    dataset_id: str = ""

search_tools = [get_rag_data, search_web_using_bocha] 

search_tool_node = ToolNode(search_tools)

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
    max_chat_step: int

    def __init__(self, agent_name: str = "advertisement_generation_agent", max_chat_step: int = 5):
        self.agent_name = agent_name
        self.max_chat_step = max_chat_step

class AdvertisementGenerationAgentState(TypedDict):
    """LangGraph Agent状态"""
    # 基本信息
    #user_query: str = ""
    product_detail: dict = {}
    background_info: str = ""
    platforms: list[str] = []
    research: str = ""
    dataset_id: str = ""
    advertisement_script: str = ""
    advertisement_result: str = ""
    text: str
    contents: list[str]
    messages: Annotated[list, add_messages]

class ReserachQuestions(TypedDict):
    questions: List[str]

class AdvertisementGenerationAgent:
    """基于LangGraph的视频生成Agent"""
    
    def __init__(self, config: AdvertisementGenerationAgentConfig):
        self.config = config
        self.app = self._build_graph()
        self.model_plus, self.model_turbo = init_model()
        self.product_detail = {'name': '', 'description': '', 'target_people':''}
        self.platforms = ['instagram', 'twitter', 'linkedin', 'blog']
        self.text_summary = ''
        self.research = ''
        self.dataset_id = ''
        self.advertisement_script = ''
        self.advertisement_result = ''
        self.messages = []
    
    async def _enough_information(self, state: AdvertisementGenerationAgentState) -> str:
        """判断是否足够信息"""
        messages = state.get("messages", [])
        if len(messages) >= self.config.max_chat_step:
            return "enough_information"

        product_detail = state.get("product_detail") or {}
        required_fields = [
            product_detail.get("name", ""),
            product_detail.get("description", ""),
            product_detail.get("target_people", ""),
        ]
        if any(not field for field in required_fields):
            return "not_enough_information"

        return "enough_information"

    async def _chatbot(self, state: AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
        """聊天机器人"""
        system_message = SystemMessage(
            content="""你是一个商品信息搜集助手，尝试通过聊天从用户获取商品的基本信息，包括商品名称、商品描述、商品目标人群等。
            如果用户没有提供足够的基本信息，请继续询问用户，直到用户提供足够的基本信息为止，
            用户提供的没有包含在商品名称、商品描述、商品目标人群中的信息，请一并收集到other information中。
            使用json格式进行输出
            {
                "product_name": "",
                "product_description": "",
                "product_target_people": "",
                "other_information":"",
                "need_more_information":"true/false",
                "response":""
            }
            把你给用户的回复放在json文件的response中。
            如果用户提供的基本信息不完整，请将need_more_information设置为true，否则设置为false。
            """
        )

        # if user_facts != "":
        #     system_message.content += f"here is the facts about the user: {user_facts}\n\n"
        # if summary != "":
        #     system_message.content += f"here is the historical conversation summary: {summary}\n\n"
        # if history != "":
        #     system_message.content += f"here is the historical conversation history that is not summarized yet: {history}\n\n"
            
        #print(f"system_message: {system_message.content}")
        response_message = await self.model_plus.ainvoke([system_message] + state.get("messages", []))

        existing_detail = state.get("product_detail") or {}
        product_detail = {
            "name": existing_detail.get("name", ""),
            "description": existing_detail.get("description", ""),
            "target_people": existing_detail.get("target_people", ""),
            "other_information": existing_detail.get("other_information", ""),
        }
        background_info = state.get("background_info", "")

        if hasattr(response_message, "content") and response_message.content:
            try:
                data = json.loads(response_message.content)
                if isinstance(data, dict):
                    product_detail["name"] = data.get("product_name", "") or product_detail["name"]
                    product_detail["description"] = data.get("product_description", "") or product_detail["description"]
                    product_detail["target_people"] = data.get("product_target_people", "") or product_detail["target_people"]
                    product_detail["other_information"] = data.get("other_information", "") or product_detail["other_information"]

                    background_info = (
                        f"product_name: {product_detail['name']}\n"
                        f"product_description: {product_detail['description']}\n"
                        f"product_target_people: {product_detail['target_people']}\n"
                        f"other_information: {product_detail['other_information']}"
                    )
            except Exception as exc:
                print(f"[advertisement._chatbot] JSON parse failed: {exc}")

        return {
            "messages": [response_message] if response_message else [],
            "product_detail": product_detail,
            "background_info": background_info,
        }
    
    # async def summary_text(self, state: AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
    #     print("******* Generating summary of the given text *************")
    #     summary = self.model_plus.invoke(state["text"]).content
    #     return {"text": state["text"], "platforms": state["platforms"], "text_summary": summary}

    async def research_node(self, state: AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
        print("******* Researching for the best content *************")
        background_info = state.get("background_info", "")
        platforms = state.get("platforms") or self.platforms
        input_ = {"background_info": background_info, "platforms": platforms}

        questions: list[str] = []
        try:
            structured = self.model_plus.with_structured_output(ReserachQuestions)
            res = structured.invoke(research_agent_prompt.invoke(input_))
            questions = res.get("questions", []) if isinstance(res, dict) else []
        except Exception as exc:
            print(f"[advertisement.research_node] 获取调研问题失败: {exc}")
            questions = []

        if not questions:
            base_topic = state.get("product_detail", {}).get("name") or state.get("background_info", "")
            fallback_question = f"{base_topic} 的核心卖点是什么？".strip()
            questions = [fallback_question]

        research = ""
        for i, ques in enumerate(questions):
            # rag_resp = get_rag_data(query=ques, dataset_id=state["dataset_id"])
            # research += "question: " + ques + "\n"
            # research += "RAG results: " + "\n\n".join(rag_resp) + "\n\n"

            try:
                web_resp = await search_web_using_bocha.ainvoke({"query": ques, "topk": 5})
            except Exception as exc:
                print(f"[advertisement.research_node] web search failed: {exc}")
                web_resp = ""

            research += f"question: {ques}\n"
            if isinstance(web_resp, str) and web_resp.strip():
                research += f"Web results:\n{web_resp.strip()}\n\n"
            else:
                research += "Web results: 暂无相关信息。\n\n"
        
        if not research:
            research = "暂无更多外部信息。"
        
        return {"platforms": platforms, "research": research}

    async def IntentMatching(self, state: AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
        print("******* Sending data to each Platfrom *************")
        # platform_nodes = []
        # for platform in state["platforms"]:
        #     platform_nodes.append(Send(platform, {"text": state["text"],"research": state["research"], "platform": platform}))
        # return platform_nodes
        platforms = state.get("platforms") or []
        text_parts: list[str] = []
        background_info = state.get("background_info", "")
        if background_info:
            text_parts.append(background_info)
        research = state.get("research", "")
        if research:
            text_parts.append(research)
        combined_text = "\n\n".join(text_parts).strip()
        return {"text": combined_text, "research": research, "platforms": platforms}

    def Insta(self, state: AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
        platforms = [p.lower() for p in state.get("platforms", [])]
        if "instagram" not in platforms:
            return {}
        res = self.model_plus.invoke(instagram_prompt.invoke({"text": state.get("text", ""), "research": state.get("research", "")}))
        return {"instagram_content": res.content}

    def Twitter(self, state: AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
        platforms = [p.lower() for p in state.get("platforms", [])]
        if "twitter" not in platforms:
            return {}
        res = self.model_plus.invoke(twitter_prompt.invoke({"text": state.get("text", ""), "research": state.get("research", "")}))
        return {"twitter_content": res.content}


    def combining_content(self, state:AdvertisementGenerationAgentState) -> AdvertisementGenerationAgentState:
        contents = []
        for key in ("instagram_content", "twitter_content", "linkedin_content", "blog_content"):
            value = state.get(key)
            if value:
                contents.append(f"{key.replace('_content', '').title()}:\n{value}")
        contents.extend([c for c in state.get("contents", []) if c])
        final_content = "\n\n".join(contents).strip()
        return {"generated_content": final_content, "advertisement_result": final_content}

    def _build_graph(self) -> StateGraph:
        """构建LangGraph状态图"""
        workflow = StateGraph(AdvertisementGenerationAgentState)
        workflow.add_node("chatbot", self._chatbot)
        #workflow.add_node("summary_node", self._summary_text)
        workflow.add_node("research_node", self.research_node)
        workflow.add_node("intent_matching_node", self.IntentMatching)
        workflow.add_node("instagram", self.Insta)
        workflow.add_node("twitter", self.Twitter)
        workflow.add_node("combine_content", self.combining_content)
        # Flow
        workflow.add_edge(START, "chatbot")
        workflow.add_conditional_edges("chatbot",
            self._enough_information,
            {
                "enough_information": "research_node",
                "not_enough_information": END
            })
        #workflow.add_edge("summary_node", "research_node")
        workflow.add_edge("research_node", "intent_matching_node")
        workflow.add_edge("intent_matching_node", "instagram")
        workflow.add_edge("intent_matching_node", "twitter")
        workflow.add_edge("twitter", "combine_content")
        workflow.add_edge("instagram", "combine_content")
        workflow.add_edge("combine_content", END)
        memory = MemorySaver()

        return workflow.compile(checkpointer=memory,)
    
    

    async def run_with_monitoring_events(
        self,
        input: AdvertisementGenerationAgentInput,
        config: Optional[RunnableConfig] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """使用事件流监控运行Agent，返回事件流"""
        initial_state = AdvertisementGenerationAgentState(
            product_detail={
                "name": "",
                "description": "",
                "target_people": "",
                "other_information": "",
            },
            background_info="",
            platforms=self.platforms,
            research="",
            dataset_id=input.dataset_id,
            advertisement_script="",
            advertisement_result="",
            text="",
            contents=[],
            messages=[HumanMessage(content=input.user_query)],
        )
        print(f"🚀 video generation agent Starting - {input.user_query}")
        cfg = config or RunnableConfig()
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
        max_chat_step=5
    )
    agent = AdvertisementGenerationAgent(config)

    user_query = "请生成一个关于女人通过医美变得光彩照人的视频"
    agent_input = AdvertisementGenerationAgentInput(user_query=user_query, dataset_id='4b8c848eb31011f08b4c22715a4cef8f')
    agent_output = asyncio.run(_run_agent(agent, agent_input))
    print(agent_output.to_dict())
