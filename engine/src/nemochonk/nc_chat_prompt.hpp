// Host-only request-to-ChatMessage conversion for the NemoChonk V15 prompt.
// This header is included by nc_http_server.hpp after its JSON types are defined.
#pragma once

#include "nc_tekken.hpp"

#include <cctype>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

static inline JVal nc_chat_string_value(const std::string& value) {
    JVal out;
    out.type = JVal::Str;
    out.s = value;
    return out;
}

static inline std::string nc_chat_arguments(const JVal* arguments) {
    if (!arguments || arguments->type == JVal::Null) return "{}";
    if (arguments->type == JVal::Str) {
        if (arguments->s.empty()) return "{}";
        JVal parsed;
        JParser parser{arguments->s, 0, true};   // strict: a text json.loads refuses stays a JSON string, as in V15
        if (parser.parse_value(parsed)) {
            parser.skip_ws();
            if (parser.pos == parser.src.size()) return py_json_dumps(parsed);
        }
        return py_json_dumps(nc_chat_string_value(arguments->s));
    }
    return py_json_dumps(*arguments);
}

static inline bool nc_chat_canonical_tools(const JVal* tools, std::string& json, std::string& err) {
    json.clear();
    if (!tools || tools->type != JVal::Arr || tools->arr.empty()) return true;
    JVal output;
    output.type = JVal::Arr;
    for (size_t i = 0; i < tools->arr.size(); ++i) {
        const JVal& source = tools->arr[i];
        const std::string index = std::to_string(i);
        if (source.type != JVal::Obj) {
            err = "tool " + index + " must be an object";
            return false;
        }
        if (const JVal* type = source.get("type")) {
            if (type->type != JVal::Str || type->s != "function") {
                err = "tool " + index + " must have type function";
                return false;
            }
        }
        const JVal* function = source.get("function");
        if (!function || function->type != JVal::Obj) {
            err = "tool " + index + " function.name must be a string";
            return false;
        }
        const JVal* name = function->get("name");
        if (!name || name->type != JVal::Str) {
            err = "tool " + index + " function.name must be a string";
            return false;
        }
        std::string description;
        if (const JVal* value = function->get("description")) {
            if (value->type == JVal::Null) {
                description.clear();
            } else if (value->type == JVal::Str) {
                description = value->s;
            } else {
                err = "tool " + index + " function.description must be a string or null";
                return false;
            }
        }
        JVal parameters;
        parameters.type = JVal::Obj;
        if (const JVal* value = function->get("parameters")) {
            if (value->type == JVal::Null) {
                // Keep the empty object made above.
            } else if (value->type == JVal::Obj) {
                parameters = *value;
            } else {
                err = "tool " + index + " function.parameters must be an object or null";
                return false;
            }
        }

        JVal canonical_function;
        canonical_function.type = JVal::Obj;
        canonical_function.obj.emplace_back("name", nc_chat_string_value(name->s));
        canonical_function.obj.emplace_back("description", nc_chat_string_value(description));
        canonical_function.obj.emplace_back("parameters", std::move(parameters));
        JVal canonical;
        canonical.type = JVal::Obj;
        canonical.obj.emplace_back("type", nc_chat_string_value("function"));
        canonical.obj.emplace_back("function", std::move(canonical_function));
        output.arr.push_back(std::move(canonical));
    }
    json = py_json_dumps(output);
    return true;
}

static inline bool nc_chat_has_image(const JVal& content) {
    if (content.type == JVal::Arr) {
        for (const auto& part : content.arr) if (nc_chat_has_image(part)) return true;
    } else if (content.type == JVal::Obj) {
        for (const auto& item : content.obj) {
            if (item.first == "type" && item.second.type == JVal::Str &&
                (item.second.s == "image" || item.second.s == "image_url" || item.second.s == "input_image")) return true;
            if (nc_chat_has_image(item.second)) return true;
        }
    }
    return false;
}

inline bool nc_build_chat_prompt(const JVal& req, const TekkenTokenizer& tok,
                                 const std::string& default_effort, std::vector<int>& ids, std::string& err) {
    ids.clear();
    err.clear();
    if (req.type != JVal::Obj) {
        err = "Invalid JSON body";
        return false;
    }
    const JVal* jmsgs = req.get("messages");
    if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
        err = "Missing messages array";
        return false;
    }

    std::vector<TekkenTokenizer::ChatMessage> messages;
    messages.reserve(jmsgs->arr.size());
    for (const JVal& jm : jmsgs->arr) {
        if (jm.type != JVal::Obj) continue;
        TekkenTokenizer::ChatMessage message;
        if (const JVal* role = jm.get("role")) message.role = role->as_str("user");
        else message.role = "user";
        if (const JVal* content = jm.get("content")) {
            if (nc_chat_has_image(*content)) {
                err = "pictures are not supported by the bare HTTP server; use strata-nemochonk --serve";
                return false;
            }
            message.content = http_detail::extract_message_text(*content);
        }
        if (const JVal* reasoning = jm.get("reasoning_content")) {
            message.reasoning_content = reasoning->as_str();
        }
        if (const JVal* id = jm.get("tool_call_id")) {
            if (id->type == JVal::Str) message.tool_call_id = id->s;
        }
        if (const JVal* calls = jm.get("tool_calls"); calls && calls->type == JVal::Arr) {
            for (const JVal& jcall : calls->arr) {
                if (jcall.type != JVal::Obj) continue;
                const JVal* function = jcall.get("function");
                const JVal* source = (function && function->type == JVal::Obj) ? function : &jcall;
                TekkenTokenizer::ToolCall call;
                if (const JVal* id = jcall.get("id")) {
                    if (id->type == JVal::Str) call.id = id->s;
                }
                if (const JVal* name = source->get("name")) call.name = name->as_str();
                call.arguments = nc_chat_arguments(source->get("arguments"));
                if (!call.name.empty()) message.tool_calls.push_back(std::move(call));
            }
        }
        messages.push_back(std::move(message));
    }

    std::string reasoning_effort = default_effort;
    if (const JVal* value = req.get("reasoning_effort")) {
        reasoning_effort = value->as_str(reasoning_effort);
    }
    if (const JVal* kwargs = req.get("chat_template_kwargs")) {
        if (const JVal* enabled = kwargs->get("enable_thinking")) {
            if (enabled->type == JVal::Bool && !enabled->b) reasoning_effort = "none";
        }
        if (const JVal* value = kwargs->get("reasoning_effort")) {
            reasoning_effort = value->as_str(reasoning_effort);
        }
    }

    // the levels this tokenizer takes are low / high / max (+ none: no settings block, thinking off); usual synonyms map
    // onto them, anything else is refused rather than written into [MODEL_SETTINGS] as a value the model never saw
    {
        std::string e;
        for (char ch : reasoning_effort) e.push_back((char)std::tolower((unsigned char)ch));
        if (e == "xhigh" || e == "maximum") e = "max";
        else if (e == "medium") e = "high";
        else if (e == "minimal") e = "low";
        else if (e == "off" || e == "disabled" || e == "false") e = "none";
        if (e != "none" && e != "low" && e != "high" && e != "max") {
            err = "reasoning_effort '" + reasoning_effort + "': this model takes none, low, high or max";
            return false;
        }
        reasoning_effort = e;
    }

    // V15 lists the tools whatever tool_choice says (mistral_common encodes request.tools as they are)
    std::string tools_json;
    if (!nc_chat_canonical_tools(req.get("tools"), tools_json, err)) return false;

    bool has_user = false;
    for (const auto& message : messages) {
        if (message.role == "user") has_user = true;
    }
    const bool has_settings = !reasoning_effort.empty() && reasoning_effort != "none";
    if (!has_user && (!tools_json.empty() || has_settings)) {
        err = "the messages have no user message";
        return false;
    }
    ids = tok.encode_chat_v15_messages(messages, reasoning_effort, tools_json);
    return true;
}

} // namespace strata::nemochonk
