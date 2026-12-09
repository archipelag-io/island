// C ABI over llama.cpp's common chat code, for src/llama_chat.rs.
//
// llama-cpp-2 0.1.150 dropped its wrapper for OpenAI-style chat templates and
// response parsing. This shim exposes the same operations against the
// llama.cpp that llama-cpp-sys-2 builds (see build.rs):
//
// - render a chat template with tools, tool choice and a JSON schema, and
//   return the prompt plus the grammar, triggers and parser llama.cpp derived
//   for it
// - parse the generated text incrementally into OpenAI-style deltas
//   (content, reasoning_content, tool_calls) and a final message
//
// Everything crosses the boundary as JSON or plain C strings. Strings the
// shim returns are malloc'd and released with island_chat_string_free().
// No C++ exception escapes: failures return a non-zero status and an error
// message.

#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "chat.h"
#include "common.h"

#include <nlohmann/json.hpp>

using ordered_json = nlohmann::ordered_json;

extern "C" {

struct island_chat_inputs {
    const char * messages_json;     // OpenAI `messages` array
    const char * tools_json;        // OpenAI `tools` array, or NULL
    const char * tool_choice;       // "auto" / "none" / "required", or NULL
    const char * json_schema;       // JSON schema the reply must follow, or NULL
    const char * reasoning_format;  // "auto", "none", "deepseek", ... or NULL
    const char * bos_token;         // text of the model's BOS token ("" if none)
    const char * eos_token;         // text of the model's EOS token ("" if none)
    bool         add_bos;           // the tokenizer adds BOS itself
    bool         add_eos;           // the tokenizer adds EOS itself
    bool         add_generation_prompt;
    bool         parallel_tool_calls;
    bool         enable_thinking;
};

struct island_chat_parser;

}  // extern "C"

struct island_chat_parser {
    common_chat_parser_params params;
    std::string               text;
    common_chat_msg           msg;       // last non-empty parse, for diffs
    common_chat_msg           last;      // last parse, empty or not
    std::vector<std::string>  tool_call_ids;
};

static char * dup_string(const std::string & value) {
    char * out = static_cast<char *>(std::malloc(value.size() + 1));
    if (out) {
        std::memcpy(out, value.data(), value.size());
        out[value.size()] = '\0';
    }
    return out;
}

static void set_error(char ** out_error, const char * message) {
    if (out_error) {
        *out_error = dup_string(message ? message : "unknown error");
    }
}

static bool non_empty(const char * s) {
    return s && s[0] != '\0';
}

static bool starts_with(const std::string & s, const std::string & prefix) {
    return !prefix.empty() && s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

static bool ends_with(const std::string & s, const std::string & suffix) {
    return !suffix.empty() && s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Same id format the earlier llama-cpp-2 wrapper used
static std::string random_id(size_t length = 32) {
    static constexpr char chars[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    static thread_local std::mt19937 generator([]() {
        std::random_device rd;
        std::seed_seq      seed{ rd(), rd(), rd(), rd(), rd(), rd(), rd(), rd() };
        return std::mt19937(seed);
    }());
    std::uniform_int_distribution<size_t> pick(0, sizeof(chars) - 2);
    std::string out(length, '\0');
    for (auto & c : out) {
        c = chars[pick(generator)];
    }
    return out;
}

// OpenAI streaming delta for one diff (as llama-server sends it)
static ordered_json diff_to_json(const common_chat_msg_diff & diff) {
    ordered_json delta = ordered_json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        ordered_json call;
        call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            call["id"]   = diff.tool_call_delta.id;
            call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            ordered_json function = ordered_json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            call["function"] = function;
        }
        delta["tool_calls"] = ordered_json::array({ call });
    }
    return delta;
}

extern "C" int island_chat_apply(const char *                       chat_template,
                                 const struct island_chat_inputs *  in,
                                 char **                            out_json,
                                 char **                            out_error) {
    if (!out_json || !in || !non_empty(chat_template) || !in->messages_json) {
        set_error(out_error, "invalid argument");
        return -1;
    }
    *out_json = nullptr;
    try {
        // No model pointer: llama-cpp-2 does not expose it. The template is
        // passed explicitly, and the BOS/EOS texts are what llama.cpp would
        // have read from the model's vocabulary.
        auto tmpls = common_chat_templates_init(nullptr, chat_template, in->bos_token ? in->bos_token : "",
                                                in->eos_token ? in->eos_token : "");

        common_chat_templates_inputs inputs;
        inputs.use_jinja             = true;
        inputs.add_generation_prompt = in->add_generation_prompt;
        inputs.parallel_tool_calls   = in->parallel_tool_calls;
        inputs.enable_thinking       = in->enable_thinking;
        inputs.messages              = common_chat_msgs_parse_oaicompat(common_json::parse(in->messages_json));
        if (non_empty(in->tools_json)) {
            inputs.tools = common_chat_tools_parse_oaicompat(common_json::parse(in->tools_json));
        }
        if (non_empty(in->tool_choice)) {
            inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(in->tool_choice);
        }
        if (non_empty(in->json_schema)) {
            inputs.json_schema = in->json_schema;
        }
        if (non_empty(in->reasoning_format)) {
            inputs.reasoning_format = common_reasoning_format_from_name(in->reasoning_format);
        }

        common_chat_params params = common_chat_templates_apply(tmpls.get(), inputs);

        // With a model, llama.cpp drops a BOS/EOS the template wrote when the
        // tokenizer adds its own; do the same so the prompt has one BOS.
        std::string prompt = params.prompt;
        if (in->add_bos && starts_with(prompt, in->bos_token ? in->bos_token : "")) {
            prompt.erase(0, std::strlen(in->bos_token));
        }
        if (in->add_eos && ends_with(prompt, in->eos_token ? in->eos_token : "")) {
            prompt.erase(prompt.size() - std::strlen(in->eos_token));
        }

        ordered_json triggers = ordered_json::array();
        for (const auto & t : params.grammar_triggers) {
            triggers.push_back({
                { "type",  static_cast<int>(t.type) },
                { "value", t.value                  },
                { "token", static_cast<int>(t.token) },
            });
        }

        ordered_json out = {
            { "prompt",            prompt                         },
            { "format",            static_cast<int>(params.format) },
            { "grammar",           params.grammar                 },
            { "grammar_lazy",      params.grammar_lazy            },
            { "grammar_triggers",  triggers                       },
            { "preserved_tokens",  params.preserved_tokens        },
            { "additional_stops",  params.additional_stops        },
            { "generation_prompt", params.generation_prompt       },
            { "parser",            params.parser                  },
        };
        *out_json = dup_string(out.dump(-1, ' ', false, nlohmann::detail::error_handler_t::replace));
        if (!*out_json) {
            set_error(out_error, "out of memory");
            return -2;
        }
        return 0;
    } catch (const std::exception & e) {
        set_error(out_error, e.what());
        return -3;
    } catch (...) {
        set_error(out_error, "unknown C++ exception");
        return -3;
    }
}

extern "C" struct island_chat_parser * island_chat_parser_new(int          format,
                                                              const char * parser,
                                                              const char * generation_prompt,
                                                              bool         parse_tool_calls,
                                                              char **      out_error) {
    try {
        auto * state                    = new island_chat_parser();
        state->params.format            = static_cast<common_chat_format>(format);
        state->params.parse_tool_calls  = parse_tool_calls;
        if (non_empty(generation_prompt)) {
            state->params.generation_prompt = generation_prompt;
        }
        if (non_empty(parser)) {
            try {
                state->params.parser.load(parser);
            } catch (...) {
                delete state;
                throw;
            }
        }
        return state;
    } catch (const std::exception & e) {
        set_error(out_error, e.what());
        return nullptr;
    } catch (...) {
        set_error(out_error, "unknown C++ exception");
        return nullptr;
    }
}

// Append generated text and reparse. Writes a JSON array of OpenAI deltas
// for whatever changed since the previous call.
extern "C" int island_chat_parser_update(struct island_chat_parser * state,
                                         const char *                text,
                                         size_t                      text_len,
                                         bool                        is_partial,
                                         char **                     out_deltas_json,
                                         char **                     out_error) {
    if (!state || !out_deltas_json || (!text && text_len > 0)) {
        set_error(out_error, "invalid argument");
        return -1;
    }
    *out_deltas_json = nullptr;
    try {
        if (text_len > 0) {
            state->text.append(text, text_len);
        }
        auto parsed = common_chat_parse(state->text, is_partial, state->params);
        parsed.set_tool_call_ids(state->tool_call_ids, [] { return random_id(); });
        state->last = parsed;

        ordered_json deltas = ordered_json::array();
        if (!parsed.empty()) {
            for (const auto & diff : common_chat_msg_diff::compute_diffs(state->msg, parsed)) {
                deltas.push_back(diff_to_json(diff));
            }
            state->msg = std::move(parsed);
        }
        *out_deltas_json = dup_string(deltas.dump(-1, ' ', false, nlohmann::detail::error_handler_t::replace));
        if (!*out_deltas_json) {
            set_error(out_error, "out of memory");
            return -2;
        }
        return 0;
    } catch (const std::exception & e) {
        set_error(out_error, e.what());
        return -3;
    } catch (...) {
        set_error(out_error, "unknown C++ exception");
        return -3;
    }
}

// The message from the latest parse, as an OpenAI assistant message
extern "C" int island_chat_parser_message(const struct island_chat_parser * state,
                                          char **                           out_json,
                                          char **                           out_error) {
    if (!state || !out_json) {
        set_error(out_error, "invalid argument");
        return -1;
    }
    *out_json = nullptr;
    try {
        *out_json = dup_string(state->last.to_json_oaicompat().dump_safe());
        if (!*out_json) {
            set_error(out_error, "out of memory");
            return -2;
        }
        return 0;
    } catch (const std::exception & e) {
        set_error(out_error, e.what());
        return -3;
    } catch (...) {
        set_error(out_error, "unknown C++ exception");
        return -3;
    }
}

extern "C" void island_chat_parser_free(struct island_chat_parser * state) {
    delete state;
}

extern "C" void island_chat_string_free(char * s) {
    std::free(s);
}
