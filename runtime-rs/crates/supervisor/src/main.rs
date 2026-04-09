use orchestra_protocol::{JsonRpcRequest, JsonRpcResponse};
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut child = Command::new("orchestra")
        .arg("bridge-stdio")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut child_stdin = child.stdin.take().ok_or("missing bridge stdin")?;
    let child_stdout = child.stdout.take().ok_or("missing bridge stdout")?;
    let mut reader = BufReader::new(child_stdout);

    let init = JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: 1,
        method: "initialize".to_string(),
        params: json!({}),
    };
    writeln!(child_stdin, "{}", serde_json::to_string(&init)?)?;

    let mut line = String::new();
    reader.read_line(&mut line)?;
    let _init_resp: JsonRpcResponse = serde_json::from_str(&line)?;

    let start = JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: 2,
        method: "session/start".to_string(),
        params: json!({}),
    };
    writeln!(child_stdin, "{}", serde_json::to_string(&start)?)?;

    line.clear();
    reader.read_line(&mut line)?;
    let started: JsonRpcResponse = serde_json::from_str(&line)?;
    let session_id = started.result["session_id"]
        .as_str()
        .unwrap_or("session-unknown")
        .to_string();

    let turn = JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: 3,
        method: "turn/run".to_string(),
        params: json!({"session_id": session_id, "query": "Analyze current project"}),
    };
    writeln!(child_stdin, "{}", serde_json::to_string(&turn)?)?;

    line.clear();
    reader.read_line(&mut line)?;
    let turn_response: JsonRpcResponse = serde_json::from_str(&line)?;
    println!("{}", serde_json::to_string_pretty(&turn_response.result)?);
    Ok(())
}
