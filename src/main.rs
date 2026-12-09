use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use dotenv;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Display;
use std::{env, fs, process};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}
#[derive(Deserialize)]
struct Skill {
    name: String,
    description: String,
}
impl Display for Skill {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "- {}: {}", self.name, self.description)
    }
}

const SKILLS_DIR: &str = ".llm/skills";

fn skill_dir(name: &str) -> String {
    format!("{SKILLS_DIR}/{name}")
}

fn with_location(name: &str, body: &str) -> String {
    format!(
        "Skill: {name} (located at {})\nPaths in the instructions below are relative to that folder.\n\n{}",
        skill_dir(name),
        body.trim()
    )
}

fn execute_tool(name: &str, arguments: &str, skills: &[Skill]) -> String {
    let args: Value = match serde_json::from_str(arguments) {
        Ok(v) => v,
        Err(e) => return format!("Error: invalid tool arguments: {e}"),
    };

    match name {
        "Read" => match args["file_path"].as_str() {
            Some(path) => {
                fs::read_to_string(path).unwrap_or_else(|e| format!("Error reading {path}: {e}"))
            }
            None => "Error: missing file_path".to_string(),
        },

        "Write" => match (args["file_path"].as_str(), args["content"].as_str()) {
            (Some(path), Some(content)) => match fs::write(path, content) {
                Ok(_) => "File written successfully".to_string(),
                Err(e) => format!("Error writing {path}: {e}"),
            },
            _ => "Error: missing file_path or content".to_string(),
        },

        "Bash" => match args["command"].as_str() {
            Some(command) => std::process::Command::new("sh")
                .arg("-c")
                .arg(command)
                .output()
                .map(|o| String::from_utf8(o.stdout).unwrap_or_default())
                .unwrap_or_else(|e| format!("Error: {e}")),
            None => "Error: missing command".to_string(),
        },

        // "Skill" => {
        //     let skill_name = args["name"].as_str().unwrap_or_default();
        //     if skills.iter().any(|s| s.name == skill_name) {
        //         fs::read_to_string(format!(".llm/skills/{skill_name}/SKILL.md"))
        //             .unwrap_or_else(|e| format!("Error reading skill {skill_name}: {e}"))
        //     } else {
        //         format!("Unknown skill: {skill_name}")
        //     }
        // }
        "Skill" => {
            let skill_name = args["name"].as_str().unwrap_or_default();
            let skill_args = args["args"].as_str().unwrap_or_default();
            if skills.iter().any(|s| s.name == skill_name) {
                match fs::read_to_string(format!("{}/SKILL.md", skill_dir(skill_name))) {
                    Ok(content) => match markdown_frontmatter::parse::<Skill>(&content) {
                        Ok((_, body)) => substitute(&with_location(skill_name, body), skill_args),
                        Err(e) => format!("Error parsing skill {skill_name}: {e}"),
                    },
                    Err(e) => format!("Error reading skill {skill_name}: {e}"),
                }
            } else {
                format!("Unknown skill: {skill_name}")
            }
        }

        _ => format!("Error: unknown tool {name}"),
    }
}

fn substitute(body: &str, arguments: &str) -> String {
    let args: Vec<&str> = arguments.split_whitespace().collect();
    let arg = |i: usize| args.get(i).copied().unwrap_or("");
    let mut out = String::new();
    let mut rest = body;

    while let Some(pos) = rest.find('$') {
        out.push_str(&rest[..pos]);
        rest = &rest[pos + 1..];

        if let Some(after) = rest.strip_prefix("ARGUMENTS") {
            // $ARGUMENTS[N] or plain $ARGUMENTS
            let indexed = after
                .strip_prefix('[')
                .and_then(|s| s.split_once(']'))
                .and_then(|(n, tail)| Some((n.parse::<usize>().ok()?, tail)));
            if let Some((i, tail)) = indexed {
                out.push_str(arg(i));
                rest = tail;
            } else {
                out.push_str(arguments);
                rest = after;
            }
        } else {
            // $N, otherwise keep the '$' as it is
            let len = rest.bytes().take_while(u8::is_ascii_digit).count();
            if let Ok(i) = rest[..len].parse::<usize>() {
                out.push_str(arg(i));
                rest = &rest[len..];
            } else {
                out.push('$');
            }
        }
    }

    out.push_str(rest);
    out
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenv::dotenv().ok();
    let args = Args::parse();

    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
        process::exit(1);
    });

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    let tools = json!([
                {
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "description": "Read and return the contents of a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path to the file to read"
                                }
                            },
                            "required": ["file_path"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Write",
                        "description": "Write content to a file",
                        "parameters": {
                            "type": "object",
                            "required": ["file_path", "content"],
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path of the file to write to"
                                },
                                "content": {
                                    "type": "string",
                                    "description": "The content to write to the file"
                                }
                            }
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "description": "Execute a shell command",
                        "parameters": {
                            "type": "object",
                            "required": ["command"],
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "The command to execute"
                                }
                            }
                        }
                    }
                },
           {
        "type": "function",
        "function": {
            "name": "Skill",
            "description": "Load a skill's instructions into the conversation",
            "parameters": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "The name of the skill to use" },
                    "args": { "type": "string", "description": "Optional arguments for the skill" }
                }
            }
        }
    }


            ]);

    let mut skills = vec![];
    if let Ok(skills_dir) = fs::read_dir(".llm/skills") {
        skills_dir
            .filter_map(|entry| entry.ok().filter(|e| e.path().is_dir()).map(|e| e.path()))
            .filter(|path| path.join("SKILL.md").is_file())
            .for_each(|path| {
                let name = path.file_name().unwrap().to_string_lossy().to_string();
                if let Ok((skill, _)) = markdown_frontmatter::parse::<Skill>(
                    &fs::read_to_string(path.join("SKILL.md")).unwrap(),
                ) {
                    if name == skill.name {
                        skills.push(skill);
                    }
                }
            });
    }

    //stack skills in the prompt
    let mut prompt = args.prompt.clone();
    let mut skill_contents: Vec<String> = Vec::new();

    while let Some(rest) = prompt.strip_prefix('/') {
        let (name, tail) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));

        if !skills.iter().any(|s| s.name == name) {
            break;
        }

        let Ok(content) = fs::read_to_string(format!(".llm/skills/{name}/SKILL.md")) else {
            break;
        };
        let Ok((_, body)) = markdown_frontmatter::parse::<Skill>(&content) else {
            break;
        };

        // skill_contents.push(body.trim().to_string());
        skill_contents.push(with_location(name, body));
        prompt = tail.trim().to_string();
    }

    //check if there is only one skill
    let prompt = if skill_contents.is_empty() {
        prompt
    } else {
        // $ARGUMENTS replaced with the leftover text
        skill_contents
            .iter()
            .map(|body| substitute(body, &prompt))
            .collect::<Vec<_>>()
            .join("\n\n")
    };

    eprintln!(
        " orint strt skills: {:?}, prompt: {:?} print ends",
        skill_contents, prompt
    );

    let mut messages = vec![
        json!({"role": "system", "content": format!(
            "You have access to the following skills:\n\n{}\n\nIf a skill matches the user's request, call the Skill tool with its name and follow the instructions it returns.",
            skills.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("\n")
        )}),
        json!({"role": "user", "content": prompt}
        ),
    ];

    loop {
        let response: Value = client
            .chat()
            .create_byot(json!({
                "messages": messages,
                "model": "anthropic/claude-haiku-4.5",
                "max_tokens": 4000,
                "tools": tools
            }))
            .await?;

        // append response message to messages
        let message = response["choices"][0]["message"].clone();
        messages.push(message.clone());

        match message["tool_calls"].as_array() {
            Some(tool_calls) if !tool_calls.is_empty() => {
                // for each tool_call: execute and append the result
                for tool_call in tool_calls {
                    let id = tool_call["id"].as_str().unwrap_or_default();
                    let name = tool_call["function"]["name"].as_str().unwrap_or_default();
                    let arguments = tool_call["function"]["arguments"].as_str().unwrap_or("{}");

                    let result = execute_tool(name, arguments, &skills);

                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": id,
                        "content": result
                    }));
                }
            }
            _ => {
                // no tool_calls: print content and exit
                println!("{}", message["content"].as_str().unwrap_or(""));
                break;
            }
        }
    }

    Ok(())
}
