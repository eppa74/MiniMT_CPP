#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <algorithm>
#include <cstdint>

inline std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = s[i];
        int len = 1;
        if ((c & 0x80) == 0) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > s.size()) len = 1;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

struct BPETokenizer {
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string, int> tok_to_id;
    std::unordered_map<std::string, int> merge_rank;
    std::unordered_map<uint32_t, std::string> byte_encoder;
    std::unordered_map<std::string, uint8_t> byte_decoder;

    std::vector<std::string> specials = {
        "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>",
        "<|user|>", "<|assistant|>",
        "<think>", "</think>", "<|end|>"
    };

    BPETokenizer() { build_byte_tables(); }

    void build_byte_tables() {
        auto is_direct = [](int b) {
            return (b >= 33 && b <= 126) ||
                   (b >= 161 && b <= 172) ||
                   (b >= 174 && b <= 255);
        };

        int n = 0;
        for (int b = 0; b < 256; ++b) {
            std::string ch;
            if (is_direct(b)) {
                ch.push_back((char)b);
            } else {
                uint32_t cp = 256 + n++;
                if (cp <= 0x7F) {
                    ch.push_back((char)cp);
                } else if (cp <= 0x7FF) {
                    ch.push_back((char)(0xC0 | (cp >> 6)));
                    ch.push_back((char)(0x80 | (cp & 0x3F)));
                } else {
                    ch.push_back((char)(0xE0 | (cp >> 12)));
                    ch.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                    ch.push_back((char)(0x80 | (cp & 0x3F)));
                }
            }
            byte_encoder[(uint32_t)b] = ch;
            byte_decoder[ch] = (uint8_t)b;
        }
    }

    bool load(const std::string& vocab_path, const std::string& merges_path) {
        std::ifstream vf(vocab_path);
        if (!vf.is_open()) return false;

        id_to_tok.clear();
        tok_to_id.clear();

        std::string line;
        while (std::getline(vf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            int id = (int)id_to_tok.size();
            id_to_tok.push_back(line);
            tok_to_id[line] = id;
        }

        std::ifstream mf(merges_path);
        merge_rank.clear();
        if (mf.is_open()) {
            int rank = 0;
            while (std::getline(mf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty() || line[0] == '#') continue;
                merge_rank[line] = rank++;
            }
        }
        return true;
    }

    int size() const { return (int)id_to_tok.size(); }

    int id(const std::string& t) const {
        auto it = tok_to_id.find(t);
        return it == tok_to_id.end() ? 1 : it->second;
    }

    int pad_id() const { return id("<|pad|>"); }
    int unk_id() const { return id("<|unk|>"); }
    int eos_id() const { return id("<|eos|>"); }
    int end_id() const { return id("<|end|>"); }
    int user_id() const { return id("<|user|>"); }
    int assistant_id() const { return id("<|assistant|>"); }
    int think_start_id() const { return id("<think>"); }
    int think_end_id() const { return id("</think>"); }

    std::vector<std::string> byte_level(const std::string& s) const {
        std::vector<std::string> out;
        for (unsigned char c : s) {
            out.push_back(byte_encoder.at((uint32_t)c));
        }
        return out;
    }

    void bpe_merge(std::vector<std::string>& parts) const {
        while (parts.size() >= 2) {
            int best_rank = 1000000000;
            int best_i = -1;
            for (int i = 0; i + 1 < (int)parts.size(); ++i) {
                std::string key = parts[i] + " " + parts[i + 1];
                auto it = merge_rank.find(key);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            parts[best_i] = parts[best_i] + parts[best_i + 1];
            parts.erase(parts.begin() + best_i + 1);
        }
    }

    std::vector<int64_t> encode_one_segment(const std::string& seg) const {
        std::vector<int64_t> ids;
        if (seg.empty()) return ids;
        auto parts = byte_level(seg);
        bpe_merge(parts);
        for (auto& p : parts) {
            auto it = tok_to_id.find(p);
            ids.push_back(it == tok_to_id.end() ? unk_id() : it->second);
        }
        return ids;
    }

    std::vector<int64_t> encode(const std::string& text) const {
        std::vector<int64_t> ids;
        size_t i = 0;
        std::string buf;

        while (i < text.size()) {
            bool matched = false;
            for (const auto& sp : specials) {
                if (text.compare(i, sp.size(), sp) == 0) {
                    if (!buf.empty()) {
                        auto sub = encode_one_segment(buf);
                        ids.insert(ids.end(), sub.begin(), sub.end());
                        buf.clear();
                    }
                    auto it = tok_to_id.find(sp);
                    ids.push_back(it == tok_to_id.end() ? unk_id() : it->second);
                    i += sp.size();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            buf.push_back(text[i]);
            ++i;
        }

        if (!buf.empty()) {
            auto sub = encode_one_segment(buf);
            ids.insert(ids.end(), sub.begin(), sub.end());
        }
        return ids;
    }

    std::string decode_token(int tid) const {
        if (tid < 0 || tid >= (int)id_to_tok.size()) return "";
        std::string t = id_to_tok[tid];

        for (const auto& sp : specials) {
            if (t == sp) return "";
        }

        std::string out;
        for (const auto& ch : split_utf8_chars(t)) {
            auto it = byte_decoder.find(ch);
            if (it != byte_decoder.end()) out.push_back((char)it->second);
            else out += ch;
        }
        return out;
    }

    std::string decode(const std::vector<int64_t>& ids) const {
        std::string out;
        for (auto id : ids) out += decode_token((int)id);
        return out;
    }
};