#ifndef MOIRAE_CHAT_TEMPLATES_H
#define MOIRAE_CHAT_TEMPLATES_H

/*
 * Canonical prompt layouts shared by engine frontends and coordinators.
 * The STX/GS/RS/SUB bytes are the prompt transport representation; the
 * placeholder "\x02" marks the position where untrusted user text is inserted.
 */

#define MOIRAE_CHAT_TEMPLATE_QWEN \
    "\x02" \
    "\x1D""<|im_start|>""\x1A" "\x1E""system\nYou are a helpful assistant.""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" \
    "\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" \
    "\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A" \
    "\x03"

#define MOIRAE_CHAT_TEMPLATE_FALCON3 \
    "\x02" "\x1E""<|user|>\n%s\n<|assistant|>\n""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_BITNET \
    "\x02" \
    "\x1D""<|begin_of_text|>""\x1A" "\x1E""User: %s""\x1A" "\x1D""<|eot_id|>""\x1A" \
    "\x1E""Assistant: ""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_JAMBA \
    "\x02" "\x1D""<|startoftext|>""\x1A" "\x1E""%s""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_ZAMBA2 \
    "\x02" \
    "\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" \
    "\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_MISTRAL \
    "\x02" "\x1D""<s>""\x1A" "\x1D""[INST]""\x1A" "\x1E""%s""\x1A" "\x1D""[/INST]""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_GRANITE_H \
    "\x02" \
    "\x1D""<|start_of_role|>""\x1A" "\x1E""system""\x1A" "\x1D""<|end_of_role|>""\x1A" \
    "\x1E""You are a helpful assistant. Please ensure responses are professional, accurate, and safe.""\x1A" \
    "\x1D""<|end_of_text|>""\x1A" "\x1E""\n""\x1A" \
    "\x1D""<|start_of_role|>""\x1A" "\x1E""user""\x1A" "\x1D""<|end_of_role|>""\x1A" \
    "\x1E""%s""\x1A" "\x1D""<|end_of_text|>""\x1A" "\x1E""\n""\x1A" \
    "\x1D""<|start_of_role|>""\x1A" "\x1E""assistant""\x1A" "\x1D""<|end_of_role|>""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_GRANITE \
    "\x02" \
    "\x1D""<|im_start|>""\x1A" "\x1E""system\n""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" \
    "\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" \
    "\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A"

#define MOIRAE_CHAT_TEMPLATE_GRANITE_THINKING \
    MOIRAE_CHAT_TEMPLATE_GRANITE "\x1D""<think>""\x1A" "\x1E""\n""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_KANANA \
    "\x02" \
    "\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" \
    "\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_DEEPSEEK_V2 \
    "\x02" "\x1D""<｜begin▁of▁sentence｜>""\x1A" "\x1E""User: %s\n\n""\x1A" \
    "\x1E""Assistant:""\x1A" "\x03"

#define MOIRAE_CHAT_TEMPLATE_DEEPSEEK \
    "\x02" "\x1D""<｜begin▁of▁sentence｜>""\x1A" "\x1D""<｜User｜>""\x1A" "\x1E""%s""\x1A" \
    "\x1D""<｜Assistant｜>""\x1A" "\x1D""<think>""\x1A" "\x1E""\n""\x03"

#define MOIRAE_CHAT_TEMPLATE_RWKV7 \
    "\x02" "\x1E""User: %s\n\nAssistant: <think></think""\x1A" "\x03"

#endif
