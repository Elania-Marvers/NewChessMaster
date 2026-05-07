#include "network_match.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <string>

namespace network {

namespace {

/**
 * @brief Encode row/col pair into algebraic coordinate.
 */
std::string squareToAlgebraic(const chess::Vec2<int>& square) {
    if (square.row < 0 || square.row >= 8 || square.col < 0 || square.col >= 8) {
        return "";
    }
    return std::string{static_cast<char>('a' + square.col), static_cast<char>('8' - square.row)};
}

} // namespace

TcpSession::TcpSession()
    : listenFd_(-1), peerFd_(-1) {}

TcpSession::~TcpSession() {
    close();
}

void TcpSession::close() {
    if (peerFd_ >= 0) {
        ::close(peerFd_);
        peerFd_ = -1;
    }
    if (listenFd_ >= 0) {
        ::close(listenFd_);
        listenFd_ = -1;
    }
}

/**
 * @brief Try to accept one pending connection only when host is idle.
 */
bool TcpSession::acceptIfWaiting() {
    if (peerFd_ >= 0 || listenFd_ < 0) {
        return peerFd_ >= 0;
    }

    const int fd = ::accept(listenFd_, nullptr, nullptr);
    if (fd < 0) {
        return (errno == EAGAIN || errno == EWOULDBLOCK) ? false : false;
    }

    peerFd_ = fd;
    ::fcntl(peerFd_, F_SETFL, O_NONBLOCK);
    return true;
}

bool TcpSession::isConnected() const {
    return peerFd_ >= 0;
}

/**
 * @brief Writes full text buffer to peer.
 */
bool TcpSession::sendLine(const std::string& line) {
    if (!isConnected()) {
        return false;
    }

    const char* data = line.c_str();
    size_t remaining = line.size();
    while (remaining > 0) {
        const ssize_t sent = ::send(peerFd_, data + (line.size() - remaining), remaining, 0);
        if (sent < 0) {
            return false;
        }
        remaining -= static_cast<size_t>(sent);
    }
    return true;
}

/**
 * @brief Reads one LF-terminated payload.
 */
bool TcpSession::receiveLine(std::string& line) {
    line.clear();
    if (!isConnected()) {
        return false;
    }

    char ch = 0;
    while (true) {
        const ssize_t got = ::recv(peerFd_, &ch, 1, MSG_DONTWAIT);
        if (got == 0) {
            close();
            return false;
        }
        if (got < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                return false;
            }
            close();
            return false;
        }

        if (ch == '\n') {
            return !line.empty();
        }
        line.push_back(ch);
    }
}

/**
 * @brief Starts listen socket and returns immediately (accept is non-blocking).
 */
bool TcpSession::host(std::uint16_t port) {
    close();

    listenFd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listenFd_ < 0) {
        return false;
    }

    int reuse = 1;
    ::setsockopt(listenFd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);

    if (::bind(listenFd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close();
        return false;
    }

    if (::listen(listenFd_, 1) < 0) {
        close();
        return false;
    }

    ::fcntl(listenFd_, F_SETFL, O_NONBLOCK);
    return true;
}

/**
 * @brief Establishes client connection.
 */
bool TcpSession::connectTo(const std::string& host, std::uint16_t port) {
    close();

    peerFd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (peerFd_ < 0) {
        return false;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);

    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        close();
        return false;
    }

    if (::connect(peerFd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close();
        return false;
    }

    ::fcntl(peerFd_, F_SETFL, O_NONBLOCK);
    return true;
}

/**
 * @brief Sends short algebraic move like e2e4.
 */
bool TcpSession::sendMove(const chess::Move& move) {
    const std::string payload = squareToAlgebraic(move.from) + squareToAlgebraic(move.to) + '\n';
    return sendLine(payload);
}

/**
 * @brief Receives and parses remote move text.
 */
bool TcpSession::receiveMove(chess::Move& move) {
    if (peerFd_ < 0 && listenFd_ >= 0) {
        acceptIfWaiting();
        if (peerFd_ < 0) {
            return false;
        }
    }

    std::string text;
    if (!receiveLine(text)) {
        return false;
    }

    chess::Board board;
    const auto parsed = board.moveFromAlgebraic(text);
    if (!parsed.has_value()) {
        return false;
    }

    move = *parsed;
    return true;
}

std::unique_ptr<INetworkSession> createDefaultSession() {
    return std::make_unique<TcpSession>();
}

} // namespace network
