#pragma once

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

bool phase_match_entry_init(const char* plugin_path);
void phase_match_entry_deinit(void);
const void* phase_match_entry_get_factory(const char* factory_id);

#ifdef __cplusplus
}
#endif
