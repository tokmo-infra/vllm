// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! GLM47 engine output → parser → HTTP SSE, using only CPU and IPC.

use futures::StreamExt as _;
use serde_json::Value as Json;
use tokio::sync::oneshot;

use super::*;

const MODEL: &str = "glm47-sse-test";

async fn app_with_glm_output(
    first: &'static str,
    tail: Option<(&'static str, EngineCoreFinishReason, oneshot::Receiver<()>)>,
) -> (axum::Router, MockEngineTask) {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake = ipc.handshake_endpoint();
    let engine = MockEngineTask::new(spawn_mock_engine_task(
        handshake.clone(),
        b"glm47-sse".to_vec(),
        move |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let req: EngineCoreRequest =
                    rmp_serde::from_slice(&add[1]).expect("decode request");
                let first_finish = tail.is_none().then_some(EngineCoreFinishReason::Length);
                send_outputs(
                    push,
                    engine_outputs_for_request(
                        &req.request_id,
                        vec![(bytes_to_token_ids(first.as_bytes()), first_finish)],
                    ),
                )
                .await;
                if let Some((tail, finish, release)) = tail {
                    release.await.expect("client must observe tool start before releasing tail");
                    send_outputs(
                        push,
                        engine_outputs_for_request(
                            &req.request_id,
                            vec![(bytes_to_token_ids(tail.as_bytes()), Some(finish))],
                        ),
                    )
                    .await;
                }
            })
        },
    ));
    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake)
            .with_model_name(MODEL)
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .expect("connect mock engine");
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()))
        .with_tool_call_parser(ParserSelection::Explicit("glm47".into()))
        .with_reasoning_parser(ParserSelection::None);
    let app = build_router(Arc::new(AppState::new(vec![MODEL.into()], chat)));
    (app, engine)
}

#[derive(Clone, Copy, Debug)]
enum Protocol {
    Chat,
    Responses,
    Messages,
}

impl Protocol {
    const ALL: [Self; 3] = [Self::Chat, Self::Responses, Self::Messages];

    fn request(self) -> (&'static str, Json) {
        let history = json!([{"role": "user", "content": "What is the weather?"}]);
        let schema = json!({"type": "object", "properties": {"days": {"type": "integer"}}});
        let function = json!({"name": "get_weather", "parameters": schema});
        match self {
            Self::Chat => (
                "/v1/chat/completions",
                json!({
                    "model": MODEL, "stream": true, "messages": history,
                    "tools": [{"type": "function", "function": function}]
                }),
            ),
            Self::Responses => (
                "/v1/responses",
                json!({
                    "model": MODEL, "stream": true, "input": history,
                    "tools": [{"type": "function", "name": "get_weather", "parameters": schema}]
                }),
            ),
            Self::Messages => (
                "/v1/messages",
                json!({
                    "model": MODEL, "stream": true, "max_tokens": 256, "messages": history,
                    "tools": [{"name": "get_weather", "input_schema": schema}]
                }),
            ),
        }
    }

    fn start(self, chunk: &Json) -> Option<(&Json, &Json, &Json)> {
        match self {
            Self::Chat => tool_deltas(std::slice::from_ref(chunk))
                .find(|call| call["function"]["name"].is_string())
                .map(|call| (&call["index"], &call["function"]["name"], &call["id"])),
            Self::Responses
                if chunk["type"] == "response.output_item.added"
                    && chunk["item"]["type"] == "function_call" =>
            {
                Some((
                    &chunk["output_index"],
                    &chunk["item"]["name"],
                    &chunk["item"]["id"],
                ))
            }
            Self::Messages
                if chunk["type"] == "content_block_start"
                    && chunk["content_block"]["type"] == "tool_use" =>
            {
                Some((
                    &chunk["index"],
                    &chunk["content_block"]["name"],
                    &chunk["content_block"]["id"],
                ))
            }
            _ => None,
        }
    }

    fn arguments(self, chunk: &Json) -> Option<(&Json, Option<&Json>, &str)> {
        match self {
            Self::Chat => tool_deltas(std::slice::from_ref(chunk)).find_map(|call| {
                let args = call["function"]["arguments"].as_str()?;
                (!args.is_empty()).then_some((&call["index"], None, args))
            }),
            Self::Responses if chunk["type"] == "response.function_call_arguments.delta" => Some((
                &chunk["output_index"],
                Some(&chunk["item_id"]),
                chunk["delta"].as_str().unwrap(),
            )),
            Self::Messages
                if chunk["type"] == "content_block_delta"
                    && chunk["delta"]["type"] == "input_json_delta" =>
            {
                Some((
                    &chunk["index"],
                    None,
                    chunk["delta"]["partial_json"].as_str().unwrap(),
                ))
            }
            _ => None,
        }
    }
}

async fn start_stream(app: &mut axum::Router, protocol: Protocol) -> Body {
    let (path, payload) = protocol.request();
    let response = app
        .call(
            Request::post(path)
                .header("content-type", "application/json")
                .header("anthropic-version", "2023-06-01")
                .body(Body::from(payload.to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK, "{protocol:?}");
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    response.into_body()
}

fn tool_deltas(chunks: &[Json]) -> impl Iterator<Item = &Json> {
    chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
}

async fn read_staged_call(
    protocol: Protocol,
    tail: &'static str,
    finish: EngineCoreFinishReason,
) -> String {
    let (release_tx, release_rx) = oneshot::channel();
    let (mut app, engine) = app_with_glm_output(
        "<tool_call>get_weather<arg_key>",
        Some((tail, finish, release_rx)),
    )
    .await;
    let mut body = start_stream(&mut app, protocol).await.into_data_stream();
    let mut wire = Vec::new();
    let mut consumed = 0;
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(frame) = body.next().await {
            wire.extend_from_slice(&frame.expect("SSE body"));
            while let Some(end) = wire[consumed..].windows(2).position(|b| b == b"\n\n") {
                let next = consumed + end + 2;
                let frame = std::str::from_utf8(&wire[consumed..next]).expect("SSE utf8");
                consumed = next;
                let chunks = sse_json_payloads(frame);
                for chunk in &chunks {
                    assert!(protocol.arguments(chunk).is_none(), "{protocol:?}");
                    if let Some((index, name, id)) = protocol.start(chunk) {
                        assert_eq!(index, 0);
                        assert_eq!(name, "get_weather");
                        assert!(id.as_str().is_some_and(|id| !id.is_empty()));
                        return;
                    }
                }
            }
        }
        panic!("SSE ended before tool start");
    })
    .await
    .unwrap_or_else(|_| panic!("{protocol:?}: tool start must arrive before closing XML"));
    release_tx.send(()).expect("release mock engine tail");

    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(frame) = body.next().await {
            wire.extend_from_slice(&frame.expect("SSE body"));
        }
    })
    .await
    .expect("drain terminal SSE");
    engine.finish().await;

    String::from_utf8(wire).expect("SSE utf8")
}

fn assert_terminal(protocol: Protocol, wire: &str, chunks: &[Json], outcome: &str) {
    let last = chunks.last().expect("terminal event");
    match protocol {
        Protocol::Chat => {
            if outcome == "error" {
                assert!(last["error"].is_object(), "{last}");
                assert!(chunks.iter().all(|c| c["choices"][0]["finish_reason"].is_null()));
            } else {
                assert_eq!(last["choices"][0]["finish_reason"], outcome);
                assert!(chunks.iter().all(|c| c.get("error").is_none()));
            }
            assert_eq!(sse_data_payloads(wire).last(), Some(&"[DONE]"));
        }
        Protocol::Responses => {
            let (event, status) = match outcome {
                "error" => ("response.failed", "failed"),
                "length" => ("response.incomplete", "incomplete"),
                _ => ("response.completed", "completed"),
            };
            assert_eq!(last["type"], event);
            assert_eq!(last["response"]["status"], status);
            assert_eq!(last["response"]["error"].is_object(), outcome == "error");
            if outcome == "length" {
                assert_eq!(
                    last["response"]["incomplete_details"]["reason"],
                    "max_output_tokens"
                );
            }
        }
        Protocol::Messages => {
            if outcome == "error" {
                assert_eq!(last["type"], "error");
                assert!(last["error"].is_object());
                assert!(chunks.iter().all(|c| c["type"] != "message_stop"));
            } else {
                assert_eq!(last["type"], "message_stop");
                let delta = chunks.iter().find(|c| c["type"] == "message_delta").unwrap();
                let stop = if outcome == "length" {
                    "max_tokens"
                } else {
                    "tool_use"
                };
                assert_eq!(delta["delta"]["stop_reason"], stop);
                assert!(chunks.iter().all(|c| c["type"] != "error"));
            }
        }
    }
}

async fn check_call(
    protocol: Protocol,
    tail: &'static str,
    finish: EngineCoreFinishReason,
    outcome: &str,
) {
    let wire = read_staged_call(protocol, tail, finish).await;
    let chunks = sse_json_payloads(&wire);
    let starts: Vec<_> = chunks.iter().filter_map(|c| protocol.start(c)).collect();
    let [(index, name, id)] = starts.as_slice() else {
        panic!("{protocol:?}: expected one tool start")
    };
    assert_eq!(**index, 0);
    assert_eq!(**name, "get_weather");
    let mut args = String::new();
    for (delta_index, item_id, fragment) in chunks.iter().filter_map(|c| protocol.arguments(c)) {
        assert_eq!(delta_index, *index);
        if let Some(item_id) = item_id {
            assert_eq!(item_id, *id);
        }
        args.push_str(fragment);
    }
    if outcome == "tool_calls" {
        assert_eq!(
            serde_json::from_str::<Json>(&args).expect("JSON arguments"),
            json!({"days": 3})
        );
    } else {
        assert!(
            args.is_empty(),
            "{protocol:?}: incomplete call published arguments"
        );
    }
    assert_terminal(protocol, &wire, &chunks, outcome);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tool_start_reaches_sse_before_xml_closes() {
    for protocol in Protocol::ALL {
        check_call(
            protocol,
            "days</arg_key><arg_value>3</arg_value></tool_call>!",
            EngineCoreFinishReason::Stop,
            "tool_calls",
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn announced_tool_with_malformed_xml_is_a_stream_error() {
    for protocol in Protocol::ALL {
        check_call(
            protocol,
            "days</arg_key><broken></tool_call>!",
            EngineCoreFinishReason::Stop,
            "error",
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn announced_tool_with_unclosed_xml_at_eos_is_a_stream_error() {
    for protocol in Protocol::ALL {
        check_call(
            protocol,
            "days</arg_key><arg_value>3!",
            EngineCoreFinishReason::Stop,
            "error",
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn announced_tool_at_token_limit_preserves_length() {
    for protocol in Protocol::ALL {
        check_call(
            protocol,
            "days</arg_key><arg_value>3",
            EngineCoreFinishReason::Length,
            "length",
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn truncated_tool_name_does_not_publish_a_call() {
    for protocol in Protocol::ALL {
        let (mut app, engine) = app_with_glm_output("<tool_call>get_wea", None).await;
        let body = to_bytes(start_stream(&mut app, protocol).await, 8192).await.expect("read SSE");
        engine.finish().await;
        let wire = std::str::from_utf8(&body).expect("SSE utf8");
        let chunks = sse_json_payloads(wire);
        assert!(
            chunks
                .iter()
                .all(|c| protocol.start(c).is_none() && protocol.arguments(c).is_none())
        );
        assert_terminal(protocol, wire, &chunks, "length");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_streaming_reassembles_the_split_name_and_typed_arguments() {
    for protocol in Protocol::ALL {
        let (tx, rx) = oneshot::channel();
        tx.send(()).unwrap();
        let (mut app, engine) = app_with_glm_output(
            "<tool_call>get_weather<arg_key>",
            Some((
                "days</arg_key><arg_value>3</arg_value></tool_call>!",
                EngineCoreFinishReason::Stop,
                rx,
            )),
        )
        .await;
        let (path, mut payload) = protocol.request();
        payload["stream"] = false.into();
        let response = app
            .call(
                Request::post(path)
                    .header("content-type", "application/json")
                    .header("anthropic-version", "2023-06-01")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        engine.finish().await;
        let json: Json = serde_json::from_slice(&body).unwrap();
        assert_eq!(status, StatusCode::OK, "{protocol:?}: {json}");
        let (name, args, id) = match protocol {
            Protocol::Chat => {
                let choice = &json["choices"][0];
                assert_eq!(choice["finish_reason"], "tool_calls");
                let [call] = choice["message"]["tool_calls"].as_array().unwrap().as_slice() else {
                    panic!("{json}")
                };
                (
                    &call["function"]["name"],
                    serde_json::from_value::<String>(call["function"]["arguments"].clone())
                        .unwrap(),
                    &call["id"],
                )
            }
            Protocol::Responses => {
                assert_eq!(json["status"], "completed");
                let mut calls = json["output"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|i| i["type"] == "function_call");
                let call = calls.next().unwrap();
                assert!(calls.next().is_none());
                (
                    &call["name"],
                    call["arguments"].as_str().unwrap().to_owned(),
                    &call["call_id"],
                )
            }
            Protocol::Messages => {
                assert_eq!(json["stop_reason"], "tool_use");
                let mut calls =
                    json["content"].as_array().unwrap().iter().filter(|i| i["type"] == "tool_use");
                let call = calls.next().unwrap();
                assert!(calls.next().is_none());
                (&call["name"], call["input"].to_string(), &call["id"])
            }
        };
        assert_eq!(name, "get_weather");
        assert!(id.as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(
            serde_json::from_str::<Json>(&args).unwrap(),
            json!({"days": 3})
        );
    }
}
