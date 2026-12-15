-- Temporary camera transport only. No rendering, actuation, controller or task data.
local sim = require 'sim'
local z = require 'simZMQ'
local context, socket, serial

function sysCall_init() end

function pipeReady()
    return socket == nil
end

function pipeOpen(port)
    assert(not socket and port > 1024 and port <= 65535 and math.floor(port) == port)
    context = z.ctx_new()
    socket = z.socket(context, z.PUSH)
    assert(z.setsockopt(socket, z.LINGER, sim.packInt32Table({0})) == 0)
    assert(z.connect(socket, 'tcp://127.0.0.1:' .. port) == 0)
    serial = 0
    return true
end

function pipeFetch(cam, token, number, width, height)
    assert(socket and number == serial + 1 and #token == 32)
    local stamp = sim.getSimulationTime()
    local rgb, size = sim.getVisionSensorImg(cam)
    local depth, zsize = sim.getVisionSensorDepth(cam, 1)
    assert(size[1] == width and size[2] == height and zsize[1] == width and zsize[2] == height)
    assert(#rgb == width * height * 3 and #depth == width * height * 4)
    assert(sim.getSimulationTime() == stamp)
    local id = string.format('%s/%d/%d/%d', token, number, width, height)
    local more = z.SNDMORE | z.DONTWAIT
    assert(z.send(socket, id, more) == #id)
    assert(z.send(socket, rgb, more) == #rgb)
    assert(z.send(socket, depth, z.DONTWAIT) == #depth)
    serial = number
    return stamp, serial
end

function sysCall_cleanup()
    if socket then z.close(socket); socket = nil end
    if context then z.ctx_term(context); context = nil end
end
