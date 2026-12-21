// Host-only checks for NemoChonk chat prompt encoding and Python JSON formatting.
#define NC_HTTP_SERVER_HOST_ONLY
#include "nc_http_server.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

using namespace strata::nemochonk;

static bool read_file(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--dumps") {
        std::string text;
        if (!read_file(argv[2], text)) {
            std::cout << "ERR cannot read input file\n";
            return 1;
        }
        JVal value;
        JParser parser{text, 0};
        if (!parser.parse_value(value)) {
            std::cout << "ERR invalid JSON\n";
            return 1;
        }
        std::cout << py_json_dumps(value);
        return 0;
    }
    if (argc == 5 && std::string(argv[1]) == "--model" && std::string(argv[3]) == "--request") {
        TekkenTokenizer tokenizer;
        std::string err;
        if (!tokenizer.load_auto(argv[2], err)) {
            std::cout << "ERR " << err << '\n';
            return 1;
        }
        std::string text;
        if (!read_file(argv[4], text)) {
            std::cout << "ERR cannot read request file\n";
            return 1;
        }
        JVal request;
        JParser parser{text, 0};
        if (!parser.parse_value(request)) {
            std::cout << "ERR invalid JSON request\n";
            return 1;
        }
        std::vector<int> ids;
        std::vector<std::string> image_urls;
        if (!nc_build_chat_prompt(request, tokenizer, "low", ids, &image_urls, err)) {
            std::cout << "ERR " << err << '\n';
            return 1;
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << ids[i];
        }
        std::cout << '\n';
        return 0;
    }
    std::cerr << "usage: nc_chat_encode_test --dumps FILE | --model DIR --request FILE\n";
    return 2;
}
