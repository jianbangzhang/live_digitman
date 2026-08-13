###############################################################################
#  Copyright (C) 2024 LiveTalking@lipku https://github.com/lipku/LiveTalking
#  email: lipku@foxmail.com
# 
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  
#       http://www.apache.org/licenses/LICENSE-2.0
# 
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
###############################################################################

# server.py
from flask import Flask, render_template,send_from_directory,request, jsonify
#from flask_sockets import Sockets
import base64
import json
#import gevent
#from gevent import pywsgi
#from geventwebsocket.handler import WebSocketHandler
import re
import os
import numpy as np
from threading import Thread,Event
#import multiprocessing
import torch.multiprocessing as mp

from aiohttp import web
import aiohttp
import aiohttp_cors
from aiortc import RTCPeerConnection, RTCSessionDescription,RTCIceServer,RTCConfiguration
from aiortc.rtcrtpsender import RTCRtpSender
from server.webrtc import HumanPlayer
from avatars.base_avatar import BaseAvatar
from llm import llm_response
import registry
from server.routes import setup_routes
from server.rtc_manager import RTCManager
from server.session_manager import session_manager

# ─── 数字人直播插件层 ───
from event_bus.event_bus import EventBus
from event_bus.events import EventType
from event_bus.pipeline import PipelineOrchestrator
from plugins.llm.persona_manager import PersonaManager
from plugins.llm.openai_compatible import OpenAICompatibleLLM
from plugins.filter.wordlist_filter import WordlistFilter
from plugins.memory.json_memory import ContextMemory

import argparse
import random
import shutil
import asyncio
import torch
from io import BytesIO
from typing import Dict
from utils.logger import logger
import copy
import gc
from dotenv import load_dotenv


app = Flask(__name__)
#sockets = Sockets(app)
opt = None
model = None
global_avatars = {} # avatar_id: payload
        

#####webrtc###############################
# rtc_manager replaces the old pcs set and duplicate offer handlers.
rtc_manager = None

def randN(N)->int:
    '''生成长度为 N的随机数 '''
    min = pow(10, N - 1)
    max = pow(10, N)
    return random.randint(min, max - 1)

def build_avatar_session(sessionid:str, params:dict)->BaseAvatar:
    opt_this = copy.deepcopy(opt)
    opt_this.sessionid = sessionid

    avatar_id = params.get('avatar',opt.avatar_id) 
    opt_this.avatar_id = avatar_id
    ref_audio = params.get('refaudio','') #音色
    ref_text = params.get('reftext','')
    if (avatar_id and avatar_id != opt.avatar_id):
        # Avoid reloading if already cached globally
        if avatar_id not in global_avatars:
            global_avatars[avatar_id] = load_avatar(avatar_id)
        avatar_this = global_avatars[avatar_id]
    else:
        # Default avatar loaded at startup
        avatar_this = global_avatars.get(opt.avatar_id)
    if ref_audio: #请求参数配置了参考音频
        opt_this.REF_FILE = ref_audio
        opt_this.REF_TEXT = ref_text
    custom_config=params.get('custom_config','') #动作编排配置
    if custom_config:
        opt_this.customopt = json.loads(custom_config)

    avatar_session = registry.create("avatar", opt.model, opt=opt_this, model=model, avatar=avatar_this)
    return avatar_session

async def offer(request):
    return await rtc_manager.handle_offer(request)

async def whep(request):
    return await rtc_manager.handle_whep(request)

async def on_shutdown(app):
    await rtc_manager.shutdown()

async def download_record(request):
    sessionid = request.match_info.get('sessionid')
    if not sessionid:
        return web.Response(status=400, text="sessionid is required")
    
    record_file = os.path.join('data', 'record', f"{sessionid}.mp4")
    
    if os.path.exists(record_file):
        return web.FileResponse(record_file)
    else:
        return web.Response(status=404, text="Record not found")


def main():
    global rtc_manager, opt, model,load_avatar
    # 解析命令行参数
    from config import parse_args
    opt = parse_args()

    # ─── 加载 avatar 插件（触发 @register 注册）──────────────────────
    _avatar_modules = {
        'musetalk':   'avatars.musetalk_avatar',
        'wav2lip':    'avatars.wav2lip_avatar',
        'ultralight': 'avatars.ultralight_avatar',
    }
    import importlib
    avatar_mod = importlib.import_module(_avatar_modules[opt.model])
    load_model = avatar_mod.load_model
    load_avatar = avatar_mod.load_avatar
    warm_up = avatar_mod.warm_up
    logger.info(opt)

    if opt.model == 'musetalk':
        model = load_model()
        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id) 
        warm_up(opt.batch_size,model)      
    elif opt.model == 'wav2lip':
        model = load_model("./models/wav2lip.pth")
        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id)
        warm_up(opt.batch_size,model,256)
    elif opt.model == 'ultralight':
        model = load_model(opt)
        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id)
        warm_up(opt.batch_size,global_avatars[opt.avatar_id],160)

    # init rtc manager
    session_manager.set_max_session(opt.max_session)
    session_manager.init_builder(build_avatar_session)
    rtc_manager = RTCManager(opt)

    # ─── 数字人直播插件初始化 ───
    logger.info("=" * 50)
    logger.info("初始化数字人直播插件层...")
    logger.info("=" * 50)

    # 1. 事件总线
    event_bus = EventBus()
    logger.info("[plugin] EventBus 就绪")

    # 2. 人设管理
    persona_manager = PersonaManager(
        config_dir="config/personas",
        active_id="default",
    )
    persona_manager.start_watching()
    logger.info(f"[plugin] PersonaManager: active={persona_manager.active.name}, personas={len(persona_manager.list_all())}")

    # 3. 内容过滤
    input_filter = None
    output_filter = None
    try:
        input_filter = WordlistFilter(
            wordlist_path="config/filter/input_blacklist.txt",
            direction="input",
        )
        output_filter = WordlistFilter(
            wordlist_path="config/filter/output_blacklist.txt",
            direction="output",
        )
        logger.info(f"[plugin] ContentFilter: input={input_filter.stats['exact_words_count']} words, output={output_filter.stats['exact_words_count']} words")
    except Exception as e:
        logger.warning(f"[plugin] ContentFilter 初始化失败: {e}")

    # 4. 上下文记忆
    context_memory = ContextMemory(
        ttl_seconds=1800,
        persist_path="data/context_memory.json",
    )
    logger.info("[plugin] ContextMemory 就绪")

    # 5. LLM 服务（优先本地 Ollama，失败则用云端）
    llm_service = None
    try:
        llm_service = OpenAICompatibleLLM(
            base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.environ.get("LLM_API_KEY", "ollama"),
            model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
        )
        healthy = asyncio.get_event_loop().run_until_complete(llm_service.health_check())
        logger.info(f"[plugin] LLM: {llm_service.model} @ {llm_service._base_url} — {'✅ 可用' if healthy else '⚠️ 不可达'}")
    except Exception as e:
        logger.warning(f"[plugin] LLM 初始化失败: {e}, 回退到内置 llm_response")

    # 6. 弹幕采集（启动时可选，通过管理后台控制）
    danmaku_collector = None

    # 7. Pipeline 编排
    pipeline = PipelineOrchestrator(
        event_bus=event_bus,
        input_filter=input_filter,
        output_filter=output_filter,
        llm=llm_service,
        persona_manager=persona_manager,
        context_memory=context_memory,
        avatar=None,  # 由会话管理器动态注入
    )
    logger.info("[plugin] Pipeline 就绪")

    # 8. 管理后台
    try:
        from admin.admin_server import AdminServer, create_admin_app
        admin_server = AdminServer()
        admin_server.wire(
            pipeline=pipeline,
            persona_manager=persona_manager,
            content_filter=input_filter,
            llm=llm_service,
            danmaku_collector=danmaku_collector,
            event_bus=event_bus,
        )
        logger.info(f"[plugin] Admin 管理后台: http://127.0.0.1:{opt.listenport}/admin/")
    except Exception as e:
        logger.warning(f"[plugin] Admin 初始化失败: {e}")
        admin_server = None

    # 9. 启动上下文记忆后台任务
    try:
        loop = asyncio.get_event_loop()
        loop.run_until_complete(context_memory.start_background_tasks())
        logger.info("[plugin] ContextMemory 后台任务已启动")
    except Exception as e:
        logger.warning(f"[plugin] ContextMemory 后台任务启动失败: {e}")

    logger.info("=" * 50)
    logger.info("插件层初始化完成")
    logger.info("=" * 50)

    # 将组件注入 aiohttp app
    appasync_plugins = {
        "event_bus": event_bus,
        "pipeline": pipeline,
        "persona_manager": persona_manager,
        "input_filter": input_filter,
        "output_filter": output_filter,
        "context_memory": context_memory,
        "llm_service": llm_service,
        "danmaku_collector": danmaku_collector,
        "admin_server": admin_server,
    }
    # share avatar_sessions (RTCManager handles it but routes.py expects it)

    # 虚拟摄像头或 RTMP 模式：启动后台渲染线程
    if opt.transport == 'virtualcam' or opt.transport == 'rtmp':
        thread_quit = Event()
        params = {}
        # session 0 for virtualcam
        session_manager.add_session('0', build_avatar_session('0', params))
        rendthrd = Thread(target=session_manager.get_session('0').render, args=(thread_quit,))
        rendthrd.start()
        if opt.transport == 'virtualcam':
            logger.info("[VirtualCam] Virtual camera output enabled - digital human will be rendered to virtual camera")

    #############################################################################
    appasync = web.Application(client_max_size=1024**2*100)
    appasync["llm_response"] = llm_response
    appasync["opt"] = opt
    appasync["rtc_manager"] = rtc_manager
    appasync.update(appasync_plugins)  # 注入所有插件组件

    appasync.on_shutdown.append(on_shutdown)
    appasync.router.add_post("/offer", offer)
    appasync.router.add_get("/record/{sessionid}", download_record)

    # 注册 server/routes.py 中的通用 API 路由
    setup_routes(appasync)

    # Configure default CORS settings.
    cors = aiohttp_cors.setup(appasync, defaults={
            "*": aiohttp_cors.ResourceOptions(
                allow_credentials=True,
                expose_headers="*",
                allow_headers="*",
            )
        })
    # Configure CORS on all routes.
    for route in list(appasync.router.routes()):
        cors.add(route)

    # /whep 注册在 CORS 之后：自行管理 OPTIONS，避免与 aiohttp_cors 冲突
    whep_resource = appasync.router.add_resource('/whep')
    whep_resource.add_route('POST', whep)
    whep_resource.add_route('OPTIONS', lambda _: web.Response(status=200))

    logger.info('start http server; http://<serverip>:'+str(opt.listenport))
    # logger.info('如果使用webrtc，推荐访问webrtc集成前端: http://<serverip>:'+str(opt.listenport)+'/dashboard.html')
    def run_server(runner):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, '0.0.0.0', opt.listenport)
        loop.run_until_complete(site.start())
        if opt.transport=='rtcpush':
            for k in range(opt.max_session):
                push_url = opt.push_url
                if k!=0:
                    push_url = opt.push_url+str(k)
                loop.run_until_complete(rtc_manager.handle_rtcpush(push_url, str(k)))
        loop.run_forever()    
    #Thread(target=run_server, args=(web.AppRunner(appasync),)).start()
    run_server(web.AppRunner(appasync))

    #app.on_shutdown.append(on_shutdown)
    #app.router.add_post("/offer", offer)

    # print('start websocket server')
    # server = pywsgi.WSGIServer(('0.0.0.0', 8000), app, handler_class=WebSocketHandler)
    # server.serve_forever()


# os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
# os.environ['MULTIPROCESSING_METHOD'] = 'forkserver'                                                    
if __name__ == '__main__':
    mp.set_start_method('spawn')
    load_dotenv()  # Load environment variables from .env file, if it exists
    main()
    
    
    
