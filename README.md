# ESN_ChatBot
Follow the instructions below to launch the chatbot.

Workflow architecture:<br>

Check this example:
![workflow_architecture](readme/ESN-Chatbot.drawio.png) 


## 1. Create the project directory

### 1.1. Create the root folder
Create a folder named `<project_name>`, at some path `~/<prefix_path>` <br>
<br>
**Command `[Command Prompt]`:**
```
mkdir "~/<prefix_path>/<project_name>"
```
**Result `[File directory]`:**
```
<prefix_path>/
        └── <project_name>/
```

### 1.2. Clone the GitHub repository
Clone this repository to a folder `Repo`, inside the root folder, `~/<prefix_path>/<project_name>` <br>
<br>
**Command `[Command Prompt]`:**
```
git clone "https://github.com/estebanhramirez/ESN_ChatBot.git" "~/<prefix_path>/<project_name>/Repo"
```
**Result `[File directory]`:**
```
<prefix_path>/
        └── <project_name>/
                    └── Repo/
                          ├── README.md
                          └── ...
```

<br>
<br>


## 2. Set-up the virtual environment

### 2.1. Create the virtual environment
Create a new folder name `venv` inside the repository folder, `~/<prefix_path>/<project_name>/Repo`, with an isolated and self-contained virtual environment <br>
<br>
**Command `[Command Prompt]`:**
```
python3.12 -m venv "~/<prefix_path>/<project_name>/Repo/venv"
```

### 2.2. Activate the virtual environment
Run the following command in Windows:<br>
<br>
**Command `[Command Prompt]`:**
```
"~\<prefix_path>\<project_name>\Repo\venv\Scripts\activate.bat"
```
We can deactivate the virtual environment using `deactivate.bat`. Please notice that the quotes are important in the path.


### 2.3. Install the required libraries
**Command `[Command Prompt]`:**
```
pip install -r "~/<prefix_path>/<project_name>/Repo/requirements.txt"
```

<br>
<br>


## 3. Set-up Ollama

### 3.1. Install OLlama
Install OLlama in your local laptop<br>
<br>
**Command `[PowerShell]`:**
```
irm https://ollama.com/install.ps1 | iex
```

### 3.2. Download the model
Download the model `llama3.2:3b` using Ollama's `pull` command:<br>
<br>
**Command `[Command Prompt | PowerShell]`:**
```
ollama pull llama3.2:3b
```
To check that the model was downloaded, list the models downloaded using Ollama's `list` command:<br>
<br>
**Command `[Command Prompt | PowerShell]`:**
```
ollama list
```

### 3.3. Start the Ollama HTTP Server/API
Launch the Ollama app. We will use it later to run the LLMs locally:<br>
<br>
**Command `[Command Prompt | PowerShell]`:**
```
ollama serve
```
Ollama runs on `port 11434` by default (bound to `127.0.0.1:11434` / `http://localhost:11434`).

<br>
<br>


## 4. Launch the ChatBot application locally
### (Optional) 4.0. Populate the vector store
Run the script to populate the chromadb vector store:<br>
<br>
**Command `[Command Prompt]`:**
```
python "~/<prefix_path>/<project_name>/Repo/create_persistent_partners_db.py"
```

### 4.1. Launch the (MCP) retrieval Server
Start the retrieval server, listening on `port 8080` (bound to `127.0.0.1:8080` / `http://localhost:8080`)<br>
<br>
**Command `[Command Prompt]`:**
```
python "~/<prefix_path>/<project_name>/Repo/mcp_servers/retrieval_server.py"
```

### 4.2. Launch the (MCP) Host application
Start the host app,  `app.py`:<br>
<br>
**Command `[Command Prompt]`:**
```
python "~/<prefix_path>/<project_name>/Repo/host_app.py"
```

<br>
<br>



## 5. Create the Cloudflared Tunnel

### 5.1. Set-up
Create the tunnel:<br>
<br>
**Command `[Command Prompt]`:**
```
# 1. Log in (browser opens; select your domain and authorize)
cloudflared tunnel login

# 2. Create the tunnel (prints a tunnel ID; the credentials file is saved in ~/.cloudflared/)
cloudflared tunnel create gradio-app

# 3. Create the DNS record
cloudflared tunnel route dns gradio-app esntestingdomain.fyi
```

### 5.2. Create the config file
Create a file named `config.yml` at path `~/.cloudflared/config.yml` (on Windows: `C:\Users\<your_username>\.cloudflared\config.yml`), with the following content:<br>
<br>
**Command `[Command Prompt]`:**
```
tunnel: gradio-app
credentials-file: C:/Users/herna/.cloudflared/e537fdb5-3041-4e49-9e09-8d2fcbbd27d9.json

ingress:
  - hostname: esntestingdomain.fyi
    service: http://127.0.0.1:7860
  - service: http_status:404
```
Notice that the sequence `e537fdb5-3041-4e49-9e09-8d2fcbbd27d9` is the tunnel ID and is printed when running `cloudflared tunnel create gradio-app` (during the set-up step 5.1). It is also the filename of the .json file in `~/.cloudflared/`.


### 5.3. Run the Tunnel
Finally run the tunnel with the following command:<br>
<br>
**Command `[Command Prompt]`:**
```
cloudflared tunnel run gradio-app
```
