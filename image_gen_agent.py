"""
A general agent for image generation.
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
from agent_tools import get_rag_data, comfyui_t2i
from langchain_core.runnables import RunnableConfig

from typing import Annotated
from langgraph.graph import add_messages
from langchain_core.messages import RemoveMessage
from util.file_uploader import upload as upload_file

@dataclass
class ImageGenerationAgentInput:
    """Agent输入"""
    user_query: str
    dataset_id: str = ""

image_tools = [comfyui_t2i]

rag_tools = [get_rag_data] 

image_tool_node = ToolNode(image_tools)
rag_tool_node = ToolNode(rag_tools)

@dataclass
class ImageGenerationAgentOutput:
    """Agent生成结果"""
    user_query: str
    result: str

    def to_dict(self):
        return {
            "user_query": self.user_query,
            "result": self.result
        }

@dataclass
class ImageGenerationAgentConfig:
    """Agent配置"""
    agent_name: str
    scene_num: int

    def __init__(self, agent_name: str = "image_generation_agent", scene_num: int = 3):
        self.agent_name = agent_name
        self.scene_num = scene_num

class ImageGenerationAgentState(TypedDict):
    """LangGraph Agent状态"""
    # 基本信息
    user_query: str = ""
    dataset_id: str = ""
    scripts: list[str] = []
    scene_count: int = 0
    scene_image_urls: list[str] = []
    image_prompt: str = ""
    messages: Annotated[list, add_messages]
    

class ImageGenerationAgent:
    """基于LangGraph的视频生成Agent"""
    
    def __init__(self, config: ImageGenerationAgentConfig):
        self.config = config
        self.app = self._build_graph()
        self.model_plus, self.model_turbo = init_model()
        self.model_script = self.model_plus.bind_tools(rag_tools)
        self.model_imagegen = self.model_turbo.bind_tools(image_tools)

    async def should_script_continue(self, state: ImageGenerationAgentState) -> str:
        messages = state["messages"]
        # Check if last message has tool_calls
        last_msg = messages[-1] if messages else None
        if last_msg and hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            return 'tools'

        return 'completed'
    # Define the function that determines whether to continue or not
    async def should_image_continue(self, state: ImageGenerationAgentState) -> str:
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
        workflow = StateGraph(ImageGenerationAgentState)
        workflow.add_node('image_tools', image_tool_node)
        workflow.add_node('rag_tools', rag_tool_node)
        workflow.add_node("script_generation", self._script_generation)
        workflow.add_node("parse_script", self._parse_script)
        workflow.add_node("prompt_generation", self._image_prompt_generation)
        workflow.add_node("image_generation", self._image_generation)
        
        workflow.set_entry_point("script_generation")
        workflow.add_conditional_edges("script_generation",
            self.should_script_continue,
            {
                "tools": "rag_tools",
                "completed": "parse_script"
            })
        workflow.add_edge('parse_script', 'prompt_generation')
        workflow.add_edge('prompt_generation', 'image_generation')
        workflow.add_conditional_edges("image_generation", self.should_image_continue, 
        {'tools': 'image_tools', 'one_scene_completed': 'prompt_generation', 'all_scene_completed': END})
        workflow.add_edge("rag_tools", "script_generation")
        workflow.add_edge("image_tools", "image_generation")
        return workflow.compile()
    
    async def _script_generation(self, state: ImageGenerationAgentState) -> ImageGenerationAgentState:
        """FFmpeg combine"""
        dataset_id = state.get('dataset_id', '')
        system_message = SystemMessage(
            content=f"""You are a story board generation expert, you should generate scene script according to user's demand,
            according to the user input, first you should call rag tool, 
            try to find information related to what user want to generate,
            the dataset_id to search the RAG database is {dataset_id},
            then you generate the script for each scene, you need write script for {self.config.scene_num} scenes, 
            a scene should consist subject, environment,
            the subject should be the main character of the image, the environment should be the background of the image,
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

    async def _parse_script(self, state: ImageGenerationAgentState) -> ImageGenerationAgentState:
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

    async def _image_prompt_generation(self, state: ImageGenerationAgentState):  
        system_message = SystemMessage(
        content=f"""你是一位Prompt优化师，旨在将用户输入的故事分镜改写为优质Prompt，使其更完整、更具表现力，同时不改变原意。
            任务要求：
            1.   对于过于简短的用户输入，在不改变原意前提下，合理推断并补充细节，使得画面更加完整好看，但是需要保留画面的主要内容（包括主体，细节，背景等）；
            2.   完善用户描述中出现的主体特征（如外貌、表情，数量、种族、姿态等）、画面风格、空间关系、镜头景别；
            3.   如果用户输入中需要在图像中生成文字内容，请把具体的文字部分用引号规范的表示，同时需要指明文字的位置（如：左上角、右下角等）和风格，这部分的文字不需要改写；
            4.   如果需要在图像中生成的文字模棱两可，应该改成具体的内容，如：用户输入：邀请函上写着名字和日期等信息，应该改为具体的文字内容： 邀请函的下方写着“姓名：张三，日期： 2025年7月”；
            5.   如果用户输入中要求生成特定的风格，应将风格保留。若用户没有指定，但画面内容适合用某种艺术风格表现，则应选择最为合适的风格。如：用户输入是古诗，则应选择中国水墨或者水彩类似的风格。如果希望生成真实的照片，则应选择纪实摄影风格或者真实摄影风格；
            6.   如果Prompt是古诗词，应该在生成的Prompt中强调中国古典元素，避免出现西方、现代、外国场景；
            7.   如果用户输入中包含逻辑关系，则应该在改写之后的prompt中保留逻辑关系。  如：用户输入为“画一个草原上的食物链”，则改写之后应该有一些箭头来表示食物链的关系。
            8.   改写之后的prompt中不应该出现任何否定词。  如：用户输入为“不要有筷子”，则改写之后的prompt中不应该出现筷子。
            9.   除了用户明确要求书写的文字内容外，**禁止增加任何额外的文字内容**。

            改写示例：
            1.   用户输入："一张学生手绘传单，上面写着：we sell waffles: 4 for _5, benefiting a youth sports fund。"
            改写输出："手绘风格的学生传单，上面用稚嫩的手写字体写着：“We sell waffles: 4 for $5”，右下角有小字注明"benefiting a youth sports fund"。  画面中，主体是一张色彩鲜艳的华夫饼图案，旁边点缀着一些简单的装饰元素，如星星、心形和小花。  背景是浅色的纸张质感，带有轻微的手绘笔触痕迹，营造出温馨可爱的氛围。  画面风格为卡通手绘风，色彩明亮且对比鲜明。"
            2.   用户输入："一张红金请柬设计，上面是霸王龙图案和如意云等传统中国元素，白色背景。  顶部用黑色文字写着“Invitation”，底部写着日期、地点和邀请人。"
            改写输出："中国风红金请柬设计，以霸王龙图案和如意云等传统中国元素为主装饰。  背景为纯白色，顶部用黑色宋体字写着“Invitation”，底部则用同样的字体风格写有具体的日期、地点和邀请人信息：“日期：2023年10月1日，地点：北京故宫博物院，邀请人：李华”。  霸王龙图案生动而威武，如意云环绕在其周围，象征吉祥如意。  整体设计融合了现代与传统的美感，色彩对比鲜明，线条流畅且富有细节。  画面中还点缀着一些精致的中国传统纹样，如莲花、祥云等，进一步增强了其文化底蕴。"
            3.   用户输入："一家繁忙的咖啡店，招牌上用中棕色草书写着“CAFE”，黑板上则用大号绿色粗体字写着“SPECIAL”"
            改写输出："繁华都市中的一家繁忙咖啡店，店内人来人往。  招牌上用中棕色草书写着“CAFE”，字体流畅而富有艺术感，悬挂在店门口的正上方。  黑板上则用大号绿色粗体字写着“SPECIAL”，字体醒目且具有强烈的视觉冲击力，放置在店内的显眼位置。  店内装饰温馨舒适，木质桌椅和复古吊灯营造出一种温暖而怀旧的氛围。  背景中可以看到忙碌的咖啡师正在专注地制作咖啡，顾客们或坐或站，享受着咖啡带来的愉悦时光。  整体画面采用纪实摄影风格，色彩饱和度适中，光线柔和自然。"
            4.   用户输入："手机挂绳展示，四个模特用挂绳把手机挂在脖子上，上半身图。"
            改写输出："时尚摄影风格，四位年轻模特展示手机挂绳的使用方式，他们将手机通过挂绳挂在脖子上。  模特们姿态各异但都显得轻松自然，其中两位模特正面朝向镜头微笑，另外两位则侧身站立，面向彼此交谈。  模特们的服装风格多样但统一为休闲风，颜色以浅色系为主，与挂绳形成鲜明对比。  挂绳本身设计简洁大方，色彩鲜艳且具有品牌标识。  背景为简约的白色或灰色调，营造出现代而干净的感觉。  镜头聚焦于模特们的上半身，突出挂绳和手机的细节。"
            5.   用户输入："一只小女孩口中含着青蛙。"
            改写输出："一只穿着粉色连衣裙的小女孩，皮肤白皙，有着大大的眼睛和俏皮的齐耳短发，她口中含着一只绿色的小青蛙。  小女孩的表情既好奇又有些惊恐。  背景是一片充满生机的森林，可以看到树木、花草以及远处若隐若现的小动物。  写实摄影风格。"
            6.   用户输入："学术风格，一个Large VL Model，先通过prompt对一个图片集合（图片集合是一些比如青铜器、青花瓷瓶等）自由的打标签得到标签集合（比如铭文解读、纹饰分析等），然后对标签集合进行去重等操作后，用过滤后的数据训一个小的Qwen-VL-Instag模型，要画出步骤间的流程，不需要slides风格"
            改写输出："学术风格插图，左上角写着标题“Large VL Model”。左侧展示VL模型对文物图像集合的分析过程，图像集合包含中国古代文物，例如青铜器和青花瓷瓶等。模型对这些图像进行自动标注，生成标签集合，下面写着“铭文解读”和“纹饰分析”；中间写着“标签去重”；右边，过滤后的数据被用于训练 Qwen-VL-Instag，写着“ Qwen-VL-Instag”。   画面风格为信息图风格，线条简洁清晰，配色以蓝灰为主，体现科技感与学术感。  整体构图逻辑严谨，信息传达明确，符合学术论文插图的视觉标准。"
            7.   用户输入："手绘小抄，水循环示意图"
            改写输出："手绘风格的水循环示意图，整体画面呈现出一幅生动形象的水循环过程图解。  画面中央是一片起伏的山脉和山谷，山谷中流淌着一条清澈的河流，河流最终汇入一片广阔的海洋。  山体和陆地上绘制有绿色植被。  画面下方为地下水层，用蓝色渐变色块表现，与地表水形成层次分明的空间关系。   太阳位于画面右上角，促使地表水蒸发，用上升的曲线箭头表示蒸发过程。  云朵漂浮在空中，由白色棉絮状绘制而成，部分云层厚重，表示水汽凝结成雨，用向下箭头连接表示降雨过程。  雨水以蓝色线条和点状符号表示，从云中落下，补充河流与地下水。   整幅图以卡通手绘风格呈现，线条柔和，色彩明亮，标注清晰。  背景为浅黄色纸张质感，带有轻微的手绘纹理。"

            下面我将给你要改写的分镜描述，请直接对该分镜描述进行忠实原意的扩写和改写，输出为英文，  
            请直接对分镜描述进行改写，不要进行多余的回复""")

        #print(f"system_message: {system_message.content}")
        scripts = state.get('scripts', [])
        scene_count = state.get("scene_count", 0)
        scene_script = scripts[scene_count]
        scene_count = scene_count + 1
        user_messages=[HumanMessage(content=f"用户输入的故事分镜是：{scene_script}")]
        response = await self.model_plus.ainvoke([system_message] + user_messages)

        image_prompt = response.content if hasattr(response, "content") else response.get("content", "")

        delete_messages = [RemoveMessage(id=msg.id) for msg in state["messages"] if hasattr(msg, 'id')]

        return {'image_prompt': image_prompt, 'scene_count': scene_count, 'messages': delete_messages}

    async def _image_generation(self, state: ImageGenerationAgentState) -> ImageGenerationAgentState:
        """FFmpeg combine"""
        image_prompt = state['image_prompt']
        print('input prompt: ', image_prompt)
        system_message = SystemMessage(
            content=f"""将输入的图像提示词作为参数，调用comfyui_t2i工具生成图像，返回图像的URL。
             输入的图像提示词是：{image_prompt}，
            """
        )
            
        #print(f"system_message: {system_message.content}")
        message_updates = await self.model_imagegen.ainvoke([system_message] + state['messages'])
        #print('video_generation llm response: ', message_updates)

        import re

        state_urls = state.get('scene_image_urls') or []
        if isinstance(state_urls, list):
            existing_urls = list(state_urls)
        else:
            existing_urls = [state_urls]

        def _extract_urls_from_content(content: Any) -> List[str]:
            collected: List[str] = []

            def _ensure_list(value: Any) -> List[Any]:
                if value is None:
                    return []
                if isinstance(value, list):
                    return value
                return [value]

            def _extract_from_text(text: str) -> List[str]:
                if not text:
                    return []
                markdown_urls = re.findall(r"\((https?://[^)]+)\)", text)
                plain_urls = re.findall(r"https?://[\w\-./?=&%#]+", text)
                urls = markdown_urls or plain_urls
                valid_exts = ('.mp4', '.mov', '.mkv', '.avi', '.webm', '.mp3', '.wav')
                filtered = [u for u in urls if u.lower().endswith(valid_exts)]
                return filtered or urls

            for item in _ensure_list(content):
                if isinstance(item, str):
                    collected.extend(_extract_from_text(item))
                elif isinstance(item, dict):
                    for value in item.values():
                        collected.extend(_extract_urls_from_content(value))
                else:
                    try:
                        collected.extend(_extract_urls_from_content(str(item)))
                    except Exception:
                        continue
            return collected

        for message in message_updates:
            extracted_urls = []
            if hasattr(message, "content"):
                extracted_urls = _extract_urls_from_content(message.content)
            if not extracted_urls:
                extracted_urls = _extract_urls_from_content(message)
            if extracted_urls:
                print('extract one: ', extracted_urls)
                existing_urls.extend(extracted_urls)

        # 去掉重复
        existing_urls = list(dict.fromkeys(existing_urls))

        return {'messages': message_updates, 'scene_image_urls': existing_urls}

    async def run_with_monitoring_events(
        self,
        input: ImageGenerationAgentInput,
        config: Optional[RunnableConfig] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """使用事件流监控运行Agent，返回事件流"""
        initial_state = ImageGenerationAgentState(
            user_query=input.user_query,
            dataset_id=input.dataset_id,
            scripts=[],
            image_desc="",
            scene_count=0,
            scene_image_urls=[],
            result="",
            messages=[HumanMessage(content=input.user_query)],
            image_prompt="",
        )
        print(f"🚀 image generation agent Starting - {input.user_query}")
        cfg = config or RunnableConfig(configurable={"scene_num": self.config.scene_num})
        async for event in self.app.astream_events(initial_state, config=cfg, version="v2"):
            #print(f"image generation event: {event}")
            yield event
        

async def _run_agent(agent: ImageGenerationAgent, agent_input: ImageGenerationAgentInput) -> ImageGenerationAgentOutput:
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
    return ImageGenerationAgentOutput(
        user_query=agent_input.user_query,
        result=result_json,
    )


if __name__ == "__main__":
    # init instance
    config = ImageGenerationAgentConfig(
        agent_name="image_generation_agent_vtes11",
        scene_num=3
    )
    agent = ImageGenerationAgent(config)

    user_query = "请生成一组关于女人通过医美变得光彩照人的图片"
    agent_input = ImageGenerationAgentInput(user_query=user_query, dataset_id='4b8c848eb31011f08b4c22715a4cef8f')
    agent_output = asyncio.run(_run_agent(agent, agent_input))
    print(agent_output.to_dict())


    

    