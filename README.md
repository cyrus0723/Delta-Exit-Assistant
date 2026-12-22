# 🎮 Delta Exit Assistant —— 多游戏结算检测托盘助手（V2）

一个用于**检测游戏结算画面**并提醒你“该下机了”的 Windows 托盘工具。  
主窗口采用左侧导航，分为“开始”“提醒设置”“模板与识别”“高级设置”四页。开始页集中显示检测状态、当前游戏和提醒时机，默认窗口下一屏显示；较小窗口保留滚动以避免内容被遮挡。

双击启动入口会打开主窗口；关闭窗口只会收起到托盘，不会停止检测。再次双击可唤起已有窗口。
在“开始”页勾选“打开助手时自动开始检测”后，下次启动会使用保存的游戏和提醒设置自动开始；该选项默认关闭。使用“再玩”模式时，倒计时从自动开始检测时重新计算。
勾选“开机自启动”可在当前 Windows 用户登录时启动助手。若也希望自动开始检测，请同时开启上述检测开关。移动免安装版后，请关闭并重新开启“开机自启动”以更新路径；卸载前也可关闭该选项。
V2 版本已升级为 **多游戏 Profile 架构**：每个游戏独立 ROI 与模板组，可在托盘中切换游戏，且支持一键抓取模板与在线微调 ROI。

---

## ✨ V2 核心特性

- ✅ **多游戏支持（GameProfile）**
  - 每个游戏一个 profile：`ROI（相对坐标） + 模板组`
  - 托盘菜单一键切换当前游戏

- ✅ **相对 ROI（适配分辨率/缩放）**
  - `roi_rel = {x,y,w,h}` 采用屏幕比例，不再写死像素
  - 支持 Windows DPI Awareness（125%/150% 等缩放更稳）

- ✅ **模板组匹配：Best Match**
  - 当前 profile 下只匹配它自己的 ROI + 模板集合
  - 不扫描多个区域，不匹配多个游戏，资源占用更可控

- ✅ **结算界面“只提示一次”**
  - 内置 **armed/hysteresis 回落机制 + cooldown 冷却**：
    - 停留在结算界面不会疯狂重复提醒
    - 退出结算（分数跌破回落阈值）才会重新武装

- ✅ **应用弹窗 + 提示音（默认）**
  - 大字置顶提醒，点击“我已了解”关闭
  - 可在“提醒设置 → 提醒方式”切换为 Windows 通知 + 提示音、仅 Windows 通知或只响铃

- ✅ **提醒模式与阻止模式**
  - 在“提醒设置 → 运行模式”切换。默认的提醒模式沿用所选提醒方式和文案。
  - 阻止模式在每次启动检测后的首次结算提醒时，显示红色置顶倒计时、播放提示音，并安排 Windows 在 5 分钟后自动关机。到时 Windows 可能强制关闭应用，请先保存文件。
  - 点弹窗里的“取消关机”或托盘里的“取消关机倒计时”手动取消。关闭弹窗、停止检测、切换模式或退出助手后，Windows 倒计时仍会继续。退出后也可以按 Win + R，输入 `shutdown /a` 取消关机。
  - “测试提醒”可预览阻止模式弹窗。

- ✅ **托盘 UI 可调参数**
  - threshold / hysteresis / cooldown / scan_interval
  - 文本模板可编辑（支持占位符）
  - “发送测试通知”一键验证

- ✅ **按目标时间延后提醒**
  - 可启用“计时提醒”，设置一个目标时间（例如 `08:00`）
  - 每个游戏各自配置“游戏大概时长”
  - 例如目标时间为 `08:00`、游戏时长为 `30` 分钟时，程序从 `07:30` 起才允许结算提醒
  - 窗口外仍会继续截图和匹配，但不会触发通知；窗口开启时，已显示的结算页可立即提醒

- ✅ **再玩 X 小时**
  - 从点击“开始检测”起计算，以 X 小时减去当前游戏预计单局时长，决定何时开始画面检测
  - 等待期间不截图；开始检测后仍须识别到结算画面才提醒
  - 停止后再次开始会重新计时；预计单局时长大于 X 小时时立即检测

- ✅ **自定义游戏与模板**
  - 托盘菜单可新建游戏，拖拽框选该游戏的结算文字区域（ROI）
  - 自动创建可持久化的游戏配置，以及胜利、失败、平局三个模板槽位
  - 进入对应结算页面后，逐项抓取模板即可开始检测

- ✅ **抓取模板（无需截图软件）**
  - 托盘菜单：`模板调整 → 抓取模板 → 抓取：胜利/失败/平局...`
  - 自动截取当前游戏 ROI 并保存为对应模板图片
  - 保存位置：`%LOCALAPPDATA%\DeltaExitAssistant\assets\templates\...`

- ✅ **ROI 调整器（roi_tuner）**
  - 托盘菜单：`模板调整 → ROI调整 → 预览 ROI / 移动 / 缩放 / 步长 / 恢复默认`
  - 调整结果存入 `config.json` 的 `roi_overrides`，不污染 profile.json
  - 适配不同玩家 UI/分辨率/字体渲染差异

---

## 🧠 工作原理（简述）

Detector 只关心一件事：

> 当前选中的 `GameProfile` → 截该 profile 的 ROI → 在该 profile 的模板组里取 best match → 达到阈值并满足回落/冷却 → 触发回调

托盘 UI 负责：
- 选择游戏 profile
- 调整参数/文案/提醒方式
- 抓取模板
- 微调 ROI

---

## 📁 项目结构（V2）
****
assets/
icon.ico
profiles/
delta.json
valorant.json
...
templates/
delta/
success.png
fail.png
valorant/
win.png
lose.png
draw.png

src/
app.py # 入口：只负责启动 TrayApp
ui_tray.py # 托盘 UI & 菜单动作（主逻辑）
ui_dialogs.py # Tk 对话框服务（线程安全）
notify.py # 通知/响铃/文本模板渲染
capture.py # 抓取 ROI 保存为模板、ROI 预览截图
roi_tuner.py # ROI 微调器（移动/缩放/步长/重置）
config_store.py # config.json 读写
detector.py # 检测核心（armed + hysteresis + cooldown）
profiles.py # profile 加载 + 资源路径解析（支持 runtime override）
roi.py # 相对 ROI → 像素 ROI


---

## 🧩 GameProfile 配置（assets/profiles/*.json）

每个游戏一个 profile，例如 `assets/profiles/valorant.json`：

```json
{
  "id": "valorant",
  "display_name": "无畏契约",
  "estimated_duration_min": 40,
  "roi_rel": { "x": 0.340104, "y": 0.301852, "w": 0.227083, "h": 0.400926 },
  "templates": [
    { "id": "valorant_win",  "label": "胜利", "path": "assets/templates/valorant/win.png" },
    { "id": "valorant_lose", "label": "败北", "path": "assets/templates/valorant/lose.png" },
    { "id": "valorant_draw", "label": "平局", "path": "assets/templates/valorant/draw.png" }
  ]
}
roi_rel 四个参数含义

x：ROI 左上角横坐标占屏幕宽度比例

y：ROI 左上角纵坐标占屏幕高度比例

w：ROI 宽度占屏幕宽度比例

h：ROI 高度占屏幕高度比例

🛠️ 使用指南（推荐流程）
1）选择游戏

托盘 → 选择游戏 → 选择对应 profile

2）校准 ROI（如果截图歪）

托盘 → 模板调整 → ROI调整

“预览 ROI”查看当前截取区域

用 “上/下/左/右”移动 ROI

用 “加宽/变窄/加高/变矮”调整大小

“设置步长”建议：

1920×1080 下：0.005 ≈ 9~10 像素

更精细：0.002

调整结果会写入 config.json（roi_overrides），不改 profile.json。

3）抓取模板

进入游戏结算界面（胜利/失败/平局）
托盘 → 模板调整 → 抓取模板 → 选择对应项（例如“抓取：胜利”）

用户自己录入的模板保存到：

`%LOCALAPPDATA%\\DeltaExitAssistant\\assets\\templates\\<game>\\<xxx>.png`

三角洲行动与无畏契约的预置模板会随程序安装，无需手动建立 `assets` 文件夹。

4）启动检测

托盘 → 启动检测
满足阈值后弹窗/响铃提醒。

5）按时间控制提醒（可选）

托盘 → 定时模式：

- 勾选“启用计时提醒”
- 设置目标时间，例如 `08:00`
- 切换到对应游戏，设置该游戏的“游戏大概时长”

例如目标时间为 `08:00`，三角洲行动大概时长为 `30` 分钟，则 `07:30` 前即使匹配到结算界面也不会提醒；从 `07:30` 起恢复正常提醒。目标时间过去后，提醒继续保持开启，避免一局超时后错过结算提醒。

6）新建自定义游戏并抓取模板

托盘 → 选择游戏 → 新建游戏：

- 输入游戏名称
- 在全屏蒙层中拖拽框选结算标题或结果文字区域，按 Enter 确认
- 程序会自动切换到新游戏，并创建 `胜利`、`失败`、`平局` 三个模板槽位
- 分别进入对应结算界面，使用“抓取模板”菜单抓取实际画面

自定义配置和模板保存在 `%LOCALAPPDATA%\\DeltaExitAssistant\\assets\\profiles\\` 与 `%LOCALAPPDATA%\\DeltaExitAssistant\\assets\\templates\\`。模板尚未抓取时可以继续切换和配置游戏，但不会触发检测，直到至少抓取一个模板。

⚙️ 高级设置（托盘 → 高级设置）

可调参数：

threshold：匹配阈值（建议 0.70~0.90）

hysteresis：回落差值（建议 0.08~0.20）

cooldown_sec：冷却时间（秒）

scan_interval_sec：扫描间隔（秒，越小越灵敏但更耗资源）

提醒方式（托盘 → 提醒设置 → 提醒方式）：

应用弹窗 + 提示音（默认，不依赖 Windows 通知开关）

Windows 通知 + 提示音

仅 Windows 通知

只响铃

通知文本：

标题/正文都可编辑，支持占位符：

{game} 当前游戏名

{label} 模板 label（来自 profile.json）

{score} 匹配分数（支持 {score:.3f}）

{id} 模板 ID

{time} 提醒时的当前时间（HH:MM）

🔊 自定义提示音

默认提示音为内置的“该下播了老铁.wav”。在托盘 → 提醒设置 → 当前提示音中，可以选择其他 WAV 文件。程序会将它复制到 `%LOCALAPPDATA%\\DeltaExitAssistant\\sounds\\custom.wav`，并在后续结算提醒时播放。选择的文件不存在或播放失败时，会回退到内置提示音。

当前版本暂只支持 WAV，不支持 MP3/OGG；也暂不支持按游戏或按结果设置不同音效、音量调节、循环播放。

📦 安装包构建

安装版使用 PyInstaller `onedir` 目录和 Inno Setup。内置游戏 profile 与模板包含在安装目录；用户数据独立保存在 `%LOCALAPPDATA%\\DeltaExitAssistant`，因此安装到受保护目录也可以保存设置。

安装 Inno Setup 6 后，在 PowerShell 中运行：

```powershell
.\scripts\build-installer.ps1 -Version 2.3.10
```

生成文件：

`release\\Delta-Exit-Assistant-Setup-2.3.10.exe`

同时生成 `release\\Delta-Exit-Assistant-Portable-2.3.10.zip`。完整解压后，根目录的“启动助手.cmd”可直接启动；“创建桌面快捷方式.cmd”会询问是否创建桌面入口。根目录的 `readme.txt` 提供简易操作说明。安装版也会在安装目录创建启动快捷方式。

程序使用 Windows 命名互斥量防止重复启动：已有助手运行时，再次双击会直接退出新实例，现有托盘及检测继续工作。

安装程序默认按当前 Windows 用户安装，不需要管理员权限，并提供开始菜单入口、可选桌面快捷方式。安装目录内的“一键卸载三角洲下机助手.exe”会启动 Inno Setup 的原生卸载程序；卸载默认保留用户的自定义模板与设置。

仍可构建单文件 EXE，但必须通过包含 `assets` 的打包配置构建；单文件 EXE 的用户数据同样保存到 `%LOCALAPPDATA%\\DeltaExitAssistant`。

🧯 常见问题
1）为什么停留在结算界面不会反复提醒？

V2 使用 “armed + hysteresis + cooldown”：

达到阈值触发一次后 armed=False

只有分数跌破 (threshold - hysteresis) 才重新 armed=True

2）为什么某个模板文件不存在会出问题？

建议先放占位图（复制 win/lose 任一张），或先用“抓取模板”生成对应文件。

3）模板截图偏了怎么办？

用 “ROI 调整 → 预览 ROI” 先把区域调准，再抓取模板。

🧭 后续可选开发项

- MP3/OGG 等更多音频格式
- 按游戏分别设置提示音
- 按胜利/失败/平局等结果分别设置提示音
- 音量调节
- 循环播放

✅ V2 版本里程碑

V2 到此为止，后续功能（如引导式抓取模板、用户自定义新增游戏、模板管理器、多屏选择等）可在此架构上继续扩展。
