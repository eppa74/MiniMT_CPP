#pragma once
#include <fstream>
#include <string>

struct ModelConfig {
    int vocab_size = 32000;
    int n_embd = 2048;
    int n_head = 16;
    int n_kv_head = 4;
    int n_layer = 20;
    int block_size = 512;
    int ff_dim = 5504;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;
};

inline void save_config(const ModelConfig& c, const std::string& path) {
    std::ofstream f(path);
    f << "vocab_size " << c.vocab_size << "\n";
    f << "n_embd " << c.n_embd << "\n";
    f << "n_head " << c.n_head << "\n";
    f << "n_kv_head " << c.n_kv_head << "\n";
    f << "n_layer " << c.n_layer << "\n";
    f << "block_size " << c.block_size << "\n";
    f << "ff_dim " << c.ff_dim << "\n";
    f << "rope_theta " << c.rope_theta << "\n";
    f << "norm_eps " << c.norm_eps << "\n";
}

inline bool load_config(ModelConfig& c, const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string k;
    double v;
    while (f >> k >> v) {
        if (k == "vocab_size") c.vocab_size = (int)v;
        else if (k == "n_embd") c.n_embd = (int)v;
        else if (k == "n_head") c.n_head = (int)v;
        else if (k == "n_kv_head") c.n_kv_head = (int)v;
        else if (k == "n_layer") c.n_layer = (int)v;
        else if (k == "block_size") c.block_size = (int)v;
        else if (k == "ff_dim") c.ff_dim = (int)v;
        else if (k == "rope_theta") c.rope_theta = (float)v;
        else if (k == "norm_eps") c.norm_eps = (float)v;
    }
    return true;
}