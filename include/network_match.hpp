// Author: Elie Renneson
// Socket transport abstraction for online games.

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "chess.hpp"

namespace network {

/**
 * @brief Contract for one opponent transport.
 */
class INetworkSession {
public:
    virtual ~INetworkSession() = default;

    /**
     * @brief Start TCP server mode and wait for one peer.
     */
    virtual bool host(std::uint16_t port) = 0;

    /**
     * @brief Connect as client to server.
     */
    virtual bool connectTo(const std::string& host, std::uint16_t port) = 0;

    /**
     * @brief True when peer socket exists.
     */
    virtual bool isConnected() const = 0;

    /**
     * @brief Send one move encoded as e2e4+newline.
     */
    virtual bool sendMove(const chess::Move& move) = 0;

    /**
     * @brief Receive one move from peer. Non-blocking.
     */
    virtual bool receiveMove(chess::Move& move) = 0;

    /**
     * @brief Release every socket handle.
     */
    virtual void close() = 0;
};

/**
 * @brief Concrete implementation over POSIX TCP sockets.
 */
class TcpSession : public INetworkSession {
public:
    TcpSession();
    ~TcpSession() override;

    bool host(std::uint16_t port) override;
    bool connectTo(const std::string& host, std::uint16_t port) override;
    bool isConnected() const override;
    bool sendMove(const chess::Move& move) override;
    bool receiveMove(chess::Move& move) override;
    void close() override;

private:
    /**
     * @brief Encode and write one line.
     */
    bool sendLine(const std::string& line);

    /**
     * @brief Read one LF terminated line non-blocking.
     */
    bool receiveLine(std::string& line);

    /**
     * @brief Accept pending peer in non-blocking host mode.
     */
    bool acceptIfWaiting();

    int listenFd_;
    int peerFd_;
};

/**
 * @brief Factory helper to keep app layer testable.
 */
std::unique_ptr<INetworkSession> createDefaultSession();

} // namespace network
